use std::sync::Arc;

use datafusion::common::Result;
use datafusion::datasource::source::{DataSource, DataSourceExec};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    DistributedLeafExec, ScaleUpLeafNodeEvent, ScaleUpLeafNodeEventResponse,
};

use crate::EagerIcebergDataSource;
use crate::eager::assign_files;

/// Like DFD's FileScanConfig scale-up handler, build one scan variant per task
/// before routing. This handler chooses task assignments; each source retains
/// the resulting local groups for routing, transport, and execution.
///
/// ```
/// use datafusion::execution::SessionStateBuilder;
/// use datafusion_distributed::DistributedExt;
/// use datafusion_distributed_iceberg::iceberg_scale_up;
///
/// let builder = SessionStateBuilder::new()
///     .with_distributed_scale_up_leaf_node_handler(iceberg_scale_up);
/// ```
pub fn iceberg_scale_up(ev: ScaleUpLeafNodeEvent) -> Option<Result<ScaleUpLeafNodeEventResponse>> {
    let exec = ev.plan.downcast_ref::<DataSourceExec>()?;
    let source = exec
        .data_source()
        .downcast_ref::<EagerIcebergDataSource>()?;
    if ev.task_count <= 1 {
        return None;
    }
    Some((|| {
        let start = std::time::Instant::now();
        let partitions_per_task = source.output_partitioning().partition_count();
        let assignments = assign_files(source.planned_files(), ev.task_count, partitions_per_task)?;
        let assign_ms = start.elapsed().as_secs_f64() * 1000.0;
        let sources = assignments
            .into_iter()
            .map(|groups| source.with_file_groups(groups))
            .collect::<Result<Vec<_>>>()?;
        let variants = sources
            .into_iter()
            .map(|source| DataSourceExec::from_data_source(source) as Arc<dyn ExecutionPlan>);
        let plan = DistributedLeafExec::try_new(Arc::clone(ev.plan), variants)?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let first_file: Vec<_> = source.planned_files().take(1).cloned().collect();
        datafusion_distributed::timing(
            "ice_scale_up",
            format_args!(
                "table={} files={} tasks={} partitions_per_task={partitions_per_task} \
                 assign_ms={assign_ms:.3} ms={ms:.3}",
                crate::timing_table(&first_file),
                source.planned_files().len(),
                ev.task_count,
            ),
        );
        Ok(ScaleUpLeafNodeEventResponse::new(Arc::new(plan)))
    })())
}
