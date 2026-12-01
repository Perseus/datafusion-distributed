use crate::output::DatasetOutput;
use arrow::array::RecordBatch;
use arrow::compute::{cast, partition};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::util::display::array_value_to_string;
use datafusion::catalog::streaming::StreamingTable;
use datafusion::common::Result;
use datafusion::common::config::HIVE_DEFAULT_PARTITION_NAME;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::object_store::buffered::BufWriter;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::prelude::{SessionConfig, SessionContext, ident};
use futures::StreamExt;
use parquet::arrow::AsyncArrowWriter;
use parquet::file::metadata::SortingColumn;
use parquet::file::properties::WriterProperties;
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use structopt::StructOpt;

/// How much memory the sort of a partitioned table can use. Past that, the sort moves rows into
/// temporary files on disk. They go in the system temp folder, which `TMPDIR` sets.
const SORT_MEMORY_LIMIT: usize = 4 * 1024 * 1024 * 1024;

/// How much of [`SORT_MEMORY_LIMIT`] we set aside for the sort's merge step.
///
/// When the sort's buffer is full, the sort merges the buffered rows into one sorted run and
/// writes the run to disk. The merge makes a copy of each row's sort key. By default, DataFusion
/// leaves room for copies as big as the rows, plus 10 MiB.
///
/// The sort key of `inventory` is three of its four columns. Its copies are bigger than the rows,
/// and with the default the merge runs out of memory. A sixth of the limit is enough for
/// `inventory`. We set aside a quarter.
const SORT_MERGE_MEMORY: usize = SORT_MEMORY_LIMIT / 4;

/// How generated tables are laid out in Parquet files, parsed from command line flags.
///
/// Every field is part of the dataset path, so datasets generated with different layouts never
/// share a directory.
#[derive(Debug, Clone, PartialEq, StructOpt)]
pub struct ParquetLayout {
    /// Approximate maximum bytes per file. A file can exceed it by up to one batch
    #[structopt(long, default_value = "134217728")]
    pub max_file_size: usize,

    /// Dictionary encoding: none, pages or arrow
    #[structopt(long, default_value = "pages")]
    pub dictionary: Dictionary,

    /// Write Parquet sorting_columns metadata for the columns the generator emits in order
    #[structopt(long)]
    pub sorted: bool,

    /// Write each table that has partition columns as one folder per partition
    #[structopt(long)]
    pub partitioned: bool,
}

impl Default for ParquetLayout {
    /// The layout the command line flags default to.
    fn default() -> Self {
        Self::from_iter(["parquet-layout"])
    }
}

impl ParquetLayout {
    /// The `key=value` path segments describing this layout, in their fixed order.
    pub fn path(&self) -> String {
        format!(
            "max_file_size={}/dictionary={}/sorted={}/partitioned={}",
            self.max_file_size, self.dictionary, self.sorted, self.partitioned,
        )
    }

    fn writer_properties(&self, schema: &Schema, sort_keys: &[&str]) -> Result<WriterProperties> {
        let mut builder =
            WriterProperties::builder().set_dictionary_enabled(self.dictionary != Dictionary::None);
        if self.sorted && !sort_keys.is_empty() {
            let sorting_columns = sort_keys
                .iter()
                .map(|name| {
                    Ok(SortingColumn {
                        column_idx: schema.index_of(name)? as i32,
                        descending: false,
                        nulls_first: false,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            builder = builder.set_sorting_columns(Some(sorting_columns));
        }
        Ok(builder.build())
    }
}

/// Which dictionary encoding generated columns use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dictionary {
    /// Plain-encoded Parquet pages only.
    None,
    /// Parquet dictionary pages, falling back to plain encoding for large dictionaries.
    Pages,
    /// Parquet dictionary pages, plus Arrow `Dictionary` types for the suite's low-cardinality
    /// string columns, which readers then load as dictionary arrays.
    Arrow,
}

impl fmt::Display for Dictionary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::Pages => write!(f, "pages"),
            Self::Arrow => write!(f, "arrow"),
        }
    }
}

impl FromStr for Dictionary {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "none" => Ok(Self::None),
            "pages" => Ok(Self::Pages),
            "arrow" => Ok(Self::Arrow),
            value => Err(format!("expected none, pages or arrow, got '{value}'")),
        }
    }
}

/// Columns of one table that the layout treats specially.
#[derive(Debug, Clone, Copy, Default)]
pub struct TableColumns {
    /// Columns the generator emits in ascending order, declared when the layout is sorted.
    pub sort_keys: &'static [&'static str],
    /// Low-cardinality string columns stored as Arrow dictionaries with [`Dictionary::Arrow`].
    pub dictionary: &'static [&'static str],
    /// The columns a partitioned layout splits the table by. Each combination of their values
    /// gets its own partition.
    pub partition_columns: &'static [&'static str],
}

/// Writes the ordered stream of batches of one table as `<table>/1.parquet`,
/// `<table>/2.parquet`, ..., starting a new file whenever the layout's file size is reached.
/// A partitioned table gets one folder per partition, with the same file names inside it:
/// `<table>/<column>=<value>/1.parquet`.
pub struct TableWriter<'a> {
    output: &'a DatasetOutput,
    layout: &'a ParquetLayout,
    table: &'a str,
    columns: TableColumns,
    /// Set up from the schema of the first batch, which every file of the table shares.
    properties: Option<WriterProperties>,
    writer: Option<AsyncArrowWriter<BufWriter>>,
    /// The folder of the partition we are writing, such as `ss_sold_date_sk=2450816/`. It is
    /// empty for a table without partitions.
    partition: String,
    /// How many files we started in the current folder.
    files: usize,
}

impl<'a> TableWriter<'a> {
    pub fn new(
        output: &'a DatasetOutput,
        layout: &'a ParquetLayout,
        table: &'a str,
        columns: TableColumns,
    ) -> Self {
        Self {
            output,
            layout,
            table,
            columns,
            properties: None,
            writer: None,
            partition: String::new(),
            files: 0,
        }
    }

    /// Whether the layout splits this table into partitions.
    pub fn is_partitioned(&self) -> bool {
        self.layout.partitioned && !self.columns.partition_columns.is_empty()
    }

    pub async fn write(&mut self, batch: RecordBatch) -> Result<()> {
        let batch = if self.layout.dictionary == Dictionary::Arrow {
            dictionary_encode(batch, self.columns.dictionary)?
        } else {
            batch
        };
        if self.properties.is_none() {
            self.properties = Some(
                self.layout
                    .writer_properties(batch.schema_ref(), self.columns.sort_keys)?,
            );
        }
        let mut writer = match self.writer.take() {
            Some(writer) => writer,
            None => {
                self.files += 1;
                AsyncArrowWriter::try_new(
                    self.output.writer(&format!(
                        "{}/{}{}.parquet",
                        self.table, self.partition, self.files
                    )),
                    batch.schema(),
                    self.properties.clone(),
                )?
            }
        };
        writer.write(&batch).await?;
        // The file can exceed the limit by up to one batch.
        if writer.bytes_written() + writer.in_progress_size() >= self.layout.max_file_size {
            writer.close().await?;
        } else {
            self.writer = Some(writer);
        }
        Ok(())
    }

    /// Writes all the batches of a partitioned table.
    ///
    /// The generator can spread the rows of one partition across the whole table. A writer that
    /// takes the rows in that order has to keep a file open for every partition until the last
    /// row. Each open file holds rows in memory.
    ///
    /// So we sort the rows by the partition columns first. The rows of a partition then arrive
    /// together. We finish one partition's files before we start the next, so we keep one file
    /// open at a time. Inside a partition, the rows stay in the order of the table's sort keys.
    pub async fn write_partitioned(
        &mut self,
        batches: impl Iterator<Item = Result<RecordBatch, ArrowError>> + Send + 'static,
    ) -> Result<()> {
        let mut batches = batches.map(|batch| Ok(batch?));
        let Some(first) = batches.next().transpose()? else {
            return Ok(());
        };
        let schema = first.schema();
        let mut partition_columns = Vec::with_capacity(self.columns.partition_columns.len());
        for column in self.columns.partition_columns {
            partition_columns.push(schema.index_of(column)?);
        }
        let batches = std::iter::once(Ok(first)).chain(batches);
        let mut sorted = sort_by_partition(schema, batches, self.columns).await?;
        while let Some(batch) = sorted.next().await {
            let batch = batch?;
            // A batch can hold rows of several partitions. We cut it into runs of rows that
            // share the same partition, and write each run into that partition's folder.
            for run in partition(batch.project(&partition_columns)?.columns())?.ranges() {
                let run = batch.slice(run.start, run.end - run.start);
                let folder = partition_folder(&run, &partition_columns)?;
                if folder != self.partition {
                    self.close_file().await?;
                    self.partition = folder;
                    self.files = 0;
                }
                self.write(run).await?;
            }
        }
        Ok(())
    }

    pub async fn close(mut self) -> Result<()> {
        self.close_file().await
    }

    async fn close_file(&mut self) -> Result<()> {
        if let Some(writer) = self.writer.take() {
            writer.close().await?;
        }
        Ok(())
    }
}

/// Sorts the batches of a table by its partition columns, and then by its sort keys. If the rows
/// don't fit in [`SORT_MEMORY_LIMIT`], the sort moves them into temporary files on disk.
async fn sort_by_partition(
    schema: SchemaRef,
    batches: impl Iterator<Item = Result<RecordBatch>> + Send + 'static,
    columns: TableColumns,
) -> Result<SendableRecordBatchStream> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_limit(SORT_MEMORY_LIMIT, 1.0)
        .build_arc()?;
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_sort_spill_reservation_bytes(SORT_MERGE_MEMORY);
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    // Ascending with nulls last, which is the order `--sorted` declares for the sort keys.
    let sort_keys = columns
        .partition_columns
        .iter()
        .chain(columns.sort_keys)
        .map(|column| ident(*column).sort(true, false))
        .collect();
    let generated = GeneratedBatches {
        schema: Arc::clone(&schema),
        batches: Mutex::new(Some(Box::new(batches))),
    };
    let table = StreamingTable::try_new(schema, vec![Arc::new(generated)])?;
    ctx.read_table(Arc::new(table))?
        .sort(sort_keys)?
        .execute_stream()
        .await
}

/// The batches of one generated table, which DataFusion reads once as the input of the sort.
struct GeneratedBatches {
    schema: SchemaRef,
    batches: Mutex<Option<Box<dyn Iterator<Item = Result<RecordBatch>> + Send>>>,
}

impl fmt::Debug for GeneratedBatches {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GeneratedBatches")
    }
}

impl PartitionStream for GeneratedBatches {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        // The sort reads the batches once. Any later call gets no rows.
        let batches = self
            .batches
            .lock()
            .ok()
            .and_then(|mut batches| batches.take());
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            futures::stream::iter(batches.into_iter().flatten()),
        ))
    }
}

/// The folder of the partition that every row of `batch` is in, such as
/// `ss_sold_date_sk=2450816/`. A null value gets the name Hive uses for it.
fn partition_folder(batch: &RecordBatch, partition_columns: &[usize]) -> Result<String> {
    let schema = batch.schema();
    let mut folder = String::new();
    for &column in partition_columns {
        let values = batch.column(column);
        let value = if values.is_null(0) {
            HIVE_DEFAULT_PARTITION_NAME.to_string()
        } else {
            array_value_to_string(values, 0)?
        };
        folder.push_str(&format!("{}={value}/", schema.field(column).name()));
    }
    Ok(folder)
}

/// Casts the given string columns to `Dictionary(UInt16, Utf8)`.
fn dictionary_encode(batch: RecordBatch, columns: &[&str]) -> Result<RecordBatch> {
    if columns.is_empty() {
        return Ok(batch);
    }
    let dictionary_type =
        DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Utf8));
    let schema = batch.schema();
    let (fields, arrays): (Vec<_>, Vec<_>) = schema
        .fields()
        .iter()
        .zip(batch.columns())
        .map(|(field, array)| {
            if columns.contains(&field.name().as_str()) {
                Ok((
                    Arc::new(Field::new(
                        field.name(),
                        dictionary_type.clone(),
                        field.is_nullable(),
                    )),
                    cast(array, &dictionary_type)?,
                ))
            } else {
                Ok((Arc::clone(field), Arc::clone(array)))
            }
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        arrays,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_layout_path() {
        assert_eq!(
            ParquetLayout::default().path(),
            "max_file_size=134217728/dictionary=pages/sorted=false/partitioned=false"
        );
    }
}
