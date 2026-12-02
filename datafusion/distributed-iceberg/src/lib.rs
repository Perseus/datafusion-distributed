//! Read-only Apache Iceberg integration for DataFusion Distributed.
//!
//! This crate ports the read path from Apache Iceberg Rust's DataFusion
//! integration, with distributed scan assignment and work delivery. It contains
//! no production Iceberg write or commit implementation.

mod common;
mod config;
mod distributed_desired_task_count_handler;
mod distributed_scale_up_handler;
mod eager;
mod file_io_codec;
mod iceberg_ext;
mod lazy;
mod proto;
mod table_provider;

pub use config::IcebergConfig;
pub use distributed_desired_task_count_handler::iceberg_desired_task_count;
pub use distributed_scale_up_handler::iceberg_scale_up;
pub use eager::EagerIcebergCodec;
pub use eager::EagerIcebergDataSource;
pub use file_io_codec::IcebergFileIOCodec;
pub use iceberg_ext::IcebergExt;
pub use iceberg_ext::IcebergIntegrationOptions;
pub use lazy::IcebergWorkUnitFeed;
pub use lazy::LazyIcebergCodec;
pub use lazy::LazyIcebergDataSource;
pub use table_provider::IcebergCatalogTableProvider;
pub use table_provider::IcebergStaticTableProvider;
pub use table_provider::IcebergTableProviderFactory;

// re-export of iceberg-rust.
pub use iceberg;

/// Temporary, for timing lines: names a scan by the table folder of its first data file.
///
/// The eager scan doesn't keep its table name, so we take the two folders above `/data/` in the
/// file path. In our warehouse layout those are the namespace and table folders, so we join them
/// with a dot, the way the planning lines print the table identifier.
#[doc(hidden)]
pub fn timing_table(tasks: &[iceberg::scan::FileScanTask]) -> String {
    let Some(task) = tasks.first() else {
        return "-".to_string();
    };
    let path = task.data_file_path();
    let table_dir = path.split("/data/").next().unwrap_or(path);
    let mut parts = table_dir.rsplit('/');
    let table = parts.next().unwrap_or("-");
    let namespace = parts.next().unwrap_or("-");
    format!("{namespace}.{table}")
}

/// Temporary: what one Iceberg scan partition did on a worker, printed once when it ends.
///
/// The reader reads several files at once and mixes their batches, so we can't time each
/// file. We count when the reader pulls each file, how long the dynamic filter checks take,
/// and how long the partition's stream spends inside `poll_next`. Time outside `poll_next` is
/// time the consumer spent elsewhere or the stream spent waiting.
#[doc(hidden)]
pub struct ScanPartitionTiming {
    label: String,
    start: std::time::Instant,
    state: std::sync::Mutex<ScanPartitionState>,
}

#[derive(Default)]
struct ScanPartitionState {
    table: Option<String>,
    files: usize,
    pruned: usize,
    prune_ns: u128,
    first_pull_ms: Option<f64>,
    last_pull_ms: f64,
    first_batch_ms: Option<f64>,
    batches: usize,
    rows: usize,
    poll_ns: u128,
    printed: bool,
}

impl ScanPartitionTiming {
    pub(crate) fn new(label: String) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            label,
            start: std::time::Instant::now(),
            state: Default::default(),
        })
    }

    fn ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1000.0
    }

    pub(crate) fn file_pulled(
        &self,
        task: &iceberg::scan::FileScanTask,
        pruned: bool,
        prune_time: std::time::Duration,
    ) {
        let ms = self.ms();
        let mut state = self.state.lock().unwrap();
        if state.table.is_none() {
            state.table = Some(timing_table(std::slice::from_ref(task)));
        }
        if pruned {
            state.pruned += 1;
        } else {
            state.files += 1;
        }
        state.prune_ns += prune_time.as_nanos();
        state.first_pull_ms.get_or_insert(ms);
        state.last_pull_ms = ms;
    }

    pub(crate) fn polled(&self, poll_time: std::time::Duration, rows: Option<usize>) {
        let ms = self.ms();
        let mut state = self.state.lock().unwrap();
        state.poll_ns += poll_time.as_nanos();
        if let Some(rows) = rows {
            state.batches += 1;
            state.rows += rows;
            state.first_batch_ms.get_or_insert(ms);
        }
    }

    pub(crate) fn finish(&self, ended: bool) {
        let ms = self.ms();
        let mut state = self.state.lock().unwrap();
        if state.printed || (state.files == 0 && state.pruned == 0) {
            return;
        }
        state.printed = true;
        datafusion_distributed::timing(
            "ice_exec_partition",
            format_args!(
                "{} table={} ended={ended} files={} pruned={} prune_ms={:.3} first_pull_ms={:.3} \
                 last_pull_ms={:.3} first_batch_ms={} batches={} rows={} poll_ms={:.3} ms={ms:.3}",
                self.label,
                state.table.as_deref().unwrap_or("-"),
                state.files,
                state.pruned,
                state.prune_ns as f64 / 1e6,
                state.first_pull_ms.unwrap_or(-1.0),
                state.last_pull_ms,
                state
                    .first_batch_ms
                    .map_or("-".to_string(), |ms| format!("{ms:.3}")),
                state.batches,
                state.rows,
                state.poll_ns as f64 / 1e6,
            ),
        );
    }
}

impl Drop for ScanPartitionTiming {
    fn drop(&mut self) {
        // A LIMIT above the scan can drop the stream before it ends.
        self.finish(false);
    }
}
