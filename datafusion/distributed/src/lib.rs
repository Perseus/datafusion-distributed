#![deny(clippy::all)]

mod codec;
mod common;
mod config_extension_ext;
mod coordinator;
mod distributed_ext;
mod distributed_planner;
mod dynamic_filtering;
mod execution_plans;
mod explain_analyze;
mod metrics;
mod passthrough_headers;
mod protocol;
mod stage;
mod work_unit_feed;
mod worker;
mod worker_resolver;

#[cfg(feature = "grpc")]
pub use arrow_ipc::CompressionType;
pub use coordinator::DistributedExec;
pub use distributed_ext::{DistributedExt, DistributedGetterExt};
pub use distributed_planner::{
    DistributedConfig, NetworkBoundary, NetworkBoundaryExt, ProducerHead, SessionStateBuilderExt,
    create_distributed_plan,
};
pub use dynamic_filtering::rewrite_distributed_plan_with_dynamic_filters;
pub use events::{
    CoordinatorToWorkerDialer, DesiredTaskCountEvent, DesiredTaskCountEventResponse,
    DesiredTaskCountHandler, RouteTaskEvent, RouteTaskEventResponse, RouteTaskHandler,
    ScaleUpLeafNodeEvent, ScaleUpLeafNodeEventResponse, ScaleUpLeafNodeHandler,
    TaskCountAnnotation, TaskFinishedEvent, TaskFinishedEventResponse, TaskFinishedHandler,
    TaskOutcome, WorkerPlanRewriteEvent, WorkerPlanRewriteEventResponse, WorkerPlanRewriteHandler,
};
pub use execution_plans::{
    BroadcastExec, DistributedLeafExec, NetworkBroadcastExec, NetworkCoalesceExec,
    NetworkShuffleExec,
};
pub use metrics::{
    AvgLatencyMetric, BytesCounterMetric, BytesMetricExt, DISTRIBUTED_DATAFUSION_TASK_ID_LABEL,
    DisplayPlanDumpOptions, DistributedMetricsFormat, FirstLatencyMetric, GaugeMetricExt,
    LatencyMetricExt, MaxGaugeMetric, MaxLatencyMetric, MinLatencyMetric, P50LatencyMetric,
    P75LatencyMetric, P95LatencyMetric, P99LatencyMetric, display_plan_dump, generate_plan_dump,
    rewrite_distributed_plan_with_metrics,
};
pub use protocol::LocalWorkerContext;

mod events;
#[cfg(any(feature = "integration", test))]
pub mod test_utils;

#[cfg(feature = "grpc")]
pub use protocol::grpc;

pub use codec::DistributedCodec;
pub use common::MaybeEncoded;
pub use worker_resolver::{WorkerResolver, get_distributed_worker_resolver};

pub use protocol::{
    ApplyDynamicFilter, ChannelResolver, CoordinatorToWorkerMsg, ExecuteTaskRequest,
    GetWorkerInfoRequest, GetWorkerInfoResponse, LoadInfo, ProducedDynamicFilter, SetPlanRequest,
    TaskCompletedDynamicFilters, TaskDynamicFilter, TaskKey, TaskMetrics, WorkUnitBatch,
    WorkUnitFeedDeclaration, WorkUnitMsg, WorkerChannel, WorkerToCoordinatorMsg,
    get_distributed_channel_resolver,
};
pub use stage::{
    DistributedTaskContext, Stage, display_plan_ascii, display_plan_graphviz, explain_analyze,
};
pub use work_unit_feed::{
    DistributedWorkUnitFeedContext, WorkUnit, WorkUnitFeed, WorkUnitFeedProto, WorkUnitFeedProvider,
};
pub use worker::{
    CoordinatorChannelResult, DefaultSessionBuilder, MappedWorkerSessionBuilder,
    MappedWorkerSessionBuilderExt, TaskData, Worker, WorkerQueryContext, WorkerSessionBuilder,
};

#[cfg(any(feature = "integration", test))]
pub use execution_plans::benchmarks::{
    LocalRepartitionBench, LocalRepartitionFixture, LocalRepartitionMode, ShuffleBench,
    ShuffleFixture, TransportBench, TransportBenchMode, TransportFixture,
};

/// Temporary, for measuring where query time goes: prints a timestamped line to stderr.
#[doc(hidden)]
pub fn timing(event: &str, details: std::fmt::Arguments<'_>) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let thread = std::thread::current();
    eprintln!(
        "DFD_TIMING t={}.{:09} ev={event} thread={}/{:?} {details}",
        now.as_secs(),
        now.subsec_nanos(),
        thread.name().unwrap_or("-"),
        thread.id(),
    );
}

/// Temporary: prints how long a pass took since `*start`, then restarts the clock.
#[doc(hidden)]
pub fn timing_lap(pass: &str, start: &mut std::time::Instant) {
    timing(
        "dfd_pass",
        format_args!("pass={pass} ms={:.3}", start.elapsed().as_secs_f64() * 1e3),
    );
    *start = std::time::Instant::now();
}

/// Temporary: counts what one `execute_task` request's partition streams produce, and prints
/// one line when the first batch comes out and one when the last stream ends.
#[doc(hidden)]
pub struct TaskStreamTiming {
    label: String,
    start: std::time::Instant,
    remaining: std::sync::atomic::AtomicUsize,
    rows: std::sync::atomic::AtomicUsize,
    batches: std::sync::atomic::AtomicUsize,
}

impl TaskStreamTiming {
    pub fn new(label: String, partitions: usize) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            label,
            start: std::time::Instant::now(),
            remaining: std::sync::atomic::AtomicUsize::new(partitions),
            rows: std::sync::atomic::AtomicUsize::new(0),
            batches: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1000.0
    }

    pub fn batch(&self, rows: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        self.rows.fetch_add(rows, Relaxed);
        if self.batches.fetch_add(1, Relaxed) == 0 {
            timing(
                "w_task_first_batch",
                format_args!("{} ms={:.3}", self.label, self.ms()),
            );
        }
    }

    pub fn partition_done(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.remaining.fetch_sub(1, Relaxed) == 1 {
            timing(
                "w_task_streams_end",
                format_args!(
                    "{} rows={} batches={} ms={:.3}",
                    self.label,
                    self.rows.load(Relaxed),
                    self.batches.load(Relaxed),
                    self.ms()
                ),
            );
        }
    }
}
