//! The job table and the single render worker.
//!
//! State is in memory and nowhere else: a restart drops every queued job and
//! every stored SVG, and a client sees 404 for an id it held across the
//! restart. That is deliberate for an anonymous demo — there is no database,
//! no persistence and no recovery, and nothing here should be given one
//! without a product decision to make the demo durable.
//!
//! One `tokio::sync::mpsc` channel is the queue and one task drains it,
//! rendering strictly one job at a time. The host serves one render at a
//! time; this module is the place that guarantee is owned.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use uuid::Uuid;

use crate::config::Config;
use crate::host::{Host, HostError, Rendered};

/// How often expired jobs are swept, so the table cannot grow without bound
/// between reads. Reads also expire on access, so this is cleanup, not truth.
const SWEEP_INTERVAL: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Queued,
    Rendering,
    Done,
    Failed,
    /// Set by `DELETE` while still queued. The id is not addressable any more
    /// (a read answers 404); the entry is removed at once.
    Cancelled,
}

impl Status {
    fn open(self) -> bool {
        matches!(self, Self::Queued | Self::Rendering)
    }
}

struct Job {
    status: Status,
    /// The client IP that holds the in-flight slot for this job.
    ip: String,
    created: Instant,
    finished: Option<Instant>,
    /// The image waits here until the worker starts the render, then it is
    /// moved out and dropped. It is never logged.
    image: Option<Vec<u8>>,
    svg: Option<String>,
    seconds: Option<f64>,
    error: Option<String>,
}

/// A read of one job, already shaped for HTTP.
#[derive(Debug, Clone)]
pub struct JobView {
    pub status: &'static str,
    pub position: Option<usize>,
    pub svg: Option<String>,
    pub seconds: Option<f64>,
    pub error: Option<String>,
}

/// The answer to an accepted submission.
#[derive(Debug, Clone, Copy)]
pub struct Accepted {
    pub position: usize,
    /// Waiting jobs at the moment of acceptance, this one included.
    pub queue_depth: usize,
}

/// Why a submission was refused. Both map to 429, with different codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    QueueFull,
    RateLimited,
}

/// The answer to a cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cancelled {
    Cancelled,
    /// Started rendering; there is no safe point to stop it any more.
    Rendering,
    /// Already done or failed.
    Finished,
    Missing,
}

struct Inner {
    jobs: HashMap<String, Job>,
    /// Submission order of every job still queued.
    order: VecDeque<String>,
    /// The job the worker is rendering now, if any.
    rendering: Option<String>,
    /// Open jobs per client IP (queued or rendering).
    in_flight: HashMap<String, u32>,
    /// Accepted submissions per client IP in the last hour.
    recent: HashMap<String, VecDeque<Instant>>,
}

impl Inner {
    /// Jobs waiting in front of a fresh submission: everything queued, plus
    /// the renderer, which is rank 1. A rendering job makes the next
    /// submission position 2.
    fn next_position(&self) -> usize {
        self.queued_count() + usize::from(self.rendering.is_some()) + 1
    }

    fn queued_count(&self) -> usize {
        self.order
            .iter()
            .filter(|id| {
                self.jobs
                    .get(*id)
                    .is_some_and(|job| job.status == Status::Queued)
            })
            .count()
    }

    /// A queued job's current rank, counted over queued jobs only.
    fn position_of(&self, id: &str) -> Option<usize> {
        let index = self
            .order
            .iter()
            .filter(|other| {
                self.jobs
                    .get(*other)
                    .is_some_and(|job| job.status == Status::Queued)
            })
            .position(|other| other == id)?;
        Some(index + 1 + usize::from(self.rendering.is_some()))
    }

    fn is_expired(&self, job: &Job, now: Instant, ttl: Duration) -> bool {
        // A render in progress is never expired out from under the worker; a
        // queued job that never started is, so a stuck queue drains itself.
        let base = match job.status {
            Status::Rendering => return false,
            Status::Queued => job.created,
            _ => job.finished.unwrap_or(job.created),
        };
        now.duration_since(base) >= ttl
    }

    /// Remove one job and its queue slot, releasing its per-IP in-flight
    /// slot if it still held one.
    fn remove(&mut self, id: &str) -> Option<Job> {
        let job = self.jobs.remove(id)?;
        if job.status.open() {
            self.release_slot(&job.ip);
        }
        self.order.retain(|other| other != id);
        if self.rendering.as_deref() == Some(id) {
            self.rendering = None;
        }
        Some(job)
    }

    fn release_slot(&mut self, ip: &str) {
        if let Some(count) = self.in_flight.get_mut(ip) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.in_flight.remove(ip);
            }
        }
    }

    /// `true` once this IP has accepted `jobs_per_ip_hour` submissions in the
    /// sliding hour.
    fn hourly_cap_reached(&self, ip: &str, cap: usize) -> bool {
        self.recent
            .get(ip)
            .is_some_and(|recent| recent.len() >= cap)
    }
}

pub struct Demo {
    cfg: Arc<Config>,
    host: Arc<Host>,
    inner: Mutex<Inner>,
    tx: mpsc::Sender<String>,
}

impl Demo {
    /// Build the table and the channel the worker will drain. The worker is
    /// not started here; [`Demo::start`] does that, so tests can hold the
    /// receiver or not start it at all.
    pub fn new(cfg: Arc<Config>, host: Arc<Host>) -> (Arc<Self>, mpsc::Receiver<String>) {
        let (tx, rx) = mpsc::channel(cfg.queue_depth.max(1));
        let demo = Arc::new(Self {
            cfg,
            host,
            inner: Mutex::new(Inner {
                jobs: HashMap::new(),
                order: VecDeque::new(),
                rendering: None,
                in_flight: HashMap::new(),
                recent: HashMap::new(),
            }),
            tx,
        });
        (demo, rx)
    }

    /// Spawn the single render worker and the expiry sweeper.
    pub fn start(self: &Arc<Self>, rx: mpsc::Receiver<String>) {
        let worker = Arc::clone(self);
        tokio::spawn(async move { worker.work(rx).await });

        let sweeper = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(SWEEP_INTERVAL).await;
                sweeper.sweep();
            }
        });
    }

    /// Accept or refuse a submission. The image is moved into the table and
    /// dropped once its render starts.
    pub fn submit(&self, ip: &str, image: Vec<u8>) -> Result<(String, Accepted), Refused> {
        let mut inner = self.inner.lock().expect("job table mutex poisoned");
        let now = Instant::now();

        {
            let recent = inner.recent.entry(ip.to_owned()).or_default();
            let hour_ago = now - Duration::from_secs(3600);
            while recent.front().is_some_and(|at| *at <= hour_ago) {
                recent.pop_front();
            }
        }
        if inner.in_flight.get(ip).copied().unwrap_or(0) > 0 {
            return Err(Refused::RateLimited);
        }
        if inner.hourly_cap_reached(ip, self.cfg.jobs_per_ip_hour as usize) {
            return Err(Refused::RateLimited);
        }
        if inner.queued_count() >= self.cfg.queue_depth {
            return Err(Refused::QueueFull);
        }

        let position = inner.next_position();
        let id = Uuid::new_v4().to_string();
        inner.jobs.insert(
            id.clone(),
            Job {
                status: Status::Queued,
                ip: ip.to_owned(),
                created: now,
                finished: None,
                image: Some(image),
                svg: None,
                seconds: None,
                error: None,
            },
        );
        inner.order.push_back(id.clone());
        *inner.in_flight.entry(ip.to_owned()).or_insert(0) += 1;
        inner
            .recent
            .entry(ip.to_owned())
            .or_default()
            .push_back(now);
        let queue_depth = inner.queued_count();

        // The queue holds cancelled-but-undrained ids too. Should those fill
        // the channel, the answer is an honest queue_full and the entry is
        // rolled back.
        if self.tx.try_send(id.clone()).is_err() {
            inner.jobs.remove(&id);
            inner.order.retain(|other| other != &id);
            inner.release_slot(ip);
            if let Some(recent) = inner.recent.get_mut(ip) {
                recent.pop_back();
            }
            return Err(Refused::QueueFull);
        }

        tracing::info!(
            job_id = %id,
            elapsed_ms = 0u64,
            position,
            queue_depth,
            "demo job queued"
        );
        Ok((
            id,
            Accepted {
                position,
                queue_depth,
            },
        ))
    }

    /// One job's public view, or `None` for unknown, cancelled and expired
    /// ids alike.
    pub fn view(&self, id: &str) -> Option<JobView> {
        let mut inner = self.inner.lock().expect("job table mutex poisoned");
        let now = Instant::now();
        let ttl = self.cfg.result_ttl;
        if inner
            .jobs
            .get(id)
            .is_some_and(|job| inner.is_expired(job, now, ttl))
        {
            inner.remove(id);
        }
        let job = inner.jobs.get(id)?;
        let (status, position) = match job.status {
            Status::Queued => ("queued", inner.position_of(id)),
            Status::Rendering => ("rendering", None),
            Status::Done => ("done", None),
            Status::Failed => ("failed", None),
            Status::Cancelled => return None,
        };
        Some(JobView {
            status,
            position,
            svg: job.svg.clone(),
            seconds: job.seconds,
            error: job.error.clone(),
        })
    }

    pub fn cancel(&self, id: &str) -> Cancelled {
        let mut inner = self.inner.lock().expect("job table mutex poisoned");
        let now = Instant::now();
        let ttl = self.cfg.result_ttl;
        if inner
            .jobs
            .get(id)
            .is_some_and(|job| inner.is_expired(job, now, ttl))
        {
            inner.remove(id);
        }
        let Some(job) = inner.jobs.get_mut(id) else {
            return Cancelled::Missing;
        };
        if job.status != Status::Queued {
            return match job.status {
                Status::Rendering => Cancelled::Rendering,
                _ => Cancelled::Finished,
            };
        }
        let ip = job.ip.clone();
        job.status = Status::Cancelled;
        job.finished = Some(now);
        job.image = None;
        inner.order.retain(|other| other != id);
        inner.release_slot(&ip);
        let queue_depth = inner.queued_count();
        tracing::info!(job_id = %id, queue_depth, "demo job cancelled");
        Cancelled::Cancelled
    }

    /// `(queued, in_flight)` for the health contract.
    pub fn snapshot(&self) -> (usize, bool) {
        let inner = self.inner.lock().expect("job table mutex poisoned");
        (inner.queued_count(), inner.rendering.is_some())
    }

    /// Remove every job past its TTL.
    pub fn sweep(&self) {
        let mut inner = self.inner.lock().expect("job table mutex poisoned");
        let now = Instant::now();
        let ttl = self.cfg.result_ttl;
        let expired: Vec<String> = inner
            .jobs
            .iter()
            .filter(|(_, job)| inner.is_expired(job, now, ttl))
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired {
            inner.remove(&id);
            tracing::info!(job_id = %id, "demo job expired");
        }
    }

    async fn work(self: Arc<Self>, mut rx: mpsc::Receiver<String>) {
        while let Some(id) = rx.recv().await {
            let Some((image, created)) = self.begin_render(&id) else {
                // Cancelled or expired before the worker reached it.
                continue;
            };
            tracing::info!(
                job_id = %id,
                elapsed_ms = created.elapsed().as_millis() as u64,
                "demo job rendering"
            );
            let outcome = self.host.render(image).await;
            self.finish(&id, created, outcome);
        }
    }

    /// Mark a job rendering, take its bytes out of the table and claim the
    /// single render slot.
    fn begin_render(&self, id: &str) -> Option<(Vec<u8>, Instant)> {
        let mut inner = self.inner.lock().expect("job table mutex poisoned");
        let job = inner.jobs.get_mut(id)?;
        if job.status != Status::Queued {
            return None;
        }
        job.status = Status::Rendering;
        let image = job.image.take()?;
        let created = job.created;
        inner.order.retain(|other| other != id);
        inner.rendering = Some(id.to_owned());
        Some((image, created))
    }

    fn finish(&self, id: &str, created: Instant, outcome: Result<Rendered, HostError>) {
        let mut inner = self.inner.lock().expect("job table mutex poisoned");
        let Some(job) = inner.jobs.get_mut(id) else {
            // Rendering jobs never expire, so the entry is always here; a
            // missing one is not worth panicking over.
            return;
        };
        let elapsed_ms = created.elapsed().as_millis() as u64;
        job.status = match &outcome {
            Ok(rendered) => {
                job.svg = Some(rendered.svg.clone());
                job.seconds = rendered.seconds;
                Status::Done
            }
            Err(error) => {
                job.error = Some(error.to_string());
                Status::Failed
            }
        };
        job.finished = Some(Instant::now());
        let ip = job.ip.clone();
        inner.rendering = None;
        inner.release_slot(&ip);
        match outcome {
            Ok(rendered) => {
                tracing::info!(job_id = %id, elapsed_ms, bytes = rendered.bytes, "demo job done")
            }
            Err(error) => tracing::warn!(job_id = %id, elapsed_ms, %error, "demo job failed"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(depth: usize, per_ip: u32) -> Arc<Config> {
        Arc::new(Config {
            port: 0,
            enabled: true,
            queue_depth: depth,
            jobs_per_ip_hour: per_ip,
            result_ttl: Duration::from_secs(60),
            host_url: "http://127.0.0.1:1".to_owned(),
            max_tokens: 1,
            request_timeout: Duration::from_secs(1),
            max_upload: 1024,
        })
    }

    #[tokio::test]
    async fn one_open_job_per_ip_and_the_hourly_cap_both_refuse() {
        let cfg = config(4, 3);
        let host = Arc::new(Host::new(Arc::clone(&cfg)));
        let (demo, _rx) = Demo::new(cfg, host);

        let (first, accepted) = demo.submit("1.2.3.4", vec![1]).unwrap();
        assert_eq!(accepted.position, 1);
        assert_eq!(accepted.queue_depth, 1);
        assert_eq!(
            demo.submit("1.2.3.4", vec![1]).unwrap_err(),
            Refused::RateLimited
        );

        let (_, accepted) = demo.submit("5.6.7.8", vec![1]).unwrap();
        assert_eq!(accepted.position, 2);
        assert_eq!(demo.view(&first).unwrap().position, Some(1));
        assert_eq!(demo.cancel(&first), Cancelled::Cancelled);
        assert!(demo.view(&first).is_none());
    }

    #[tokio::test]
    async fn queue_full_counts_waiting_jobs() {
        let cfg = config(1, 100);
        let host = Arc::new(Host::new(Arc::clone(&cfg)));
        let (demo, _rx) = Demo::new(cfg, host);

        demo.submit("1.1.1.1", vec![1]).unwrap();
        assert_eq!(
            demo.submit("2.2.2.2", vec![1]).unwrap_err(),
            Refused::QueueFull
        );
    }
}
