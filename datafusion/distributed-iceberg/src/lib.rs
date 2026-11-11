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
/// file path, which are the namespace and table folders in our warehouse layout.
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
    format!("{namespace}/{table}")
}
