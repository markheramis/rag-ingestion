// =============================================================================
// main.rs - CLI Entry Point and Sequential Processing
// =============================================================================
//
// This is the main entry point for the ingest-vault CLI tool.
// It handles:
// - Sequential file processing for stable resource usage
// - LLM-based semantic chunking
// - Summary statistics
//
// Configuration is delegated to the config module.
//
// Key Rust concepts demonstrated:
// - The #[tokio::main] macro for async main
// - Sequential async processing for stability
// =============================================================================

// Module declarations - these tell Rust to look for these files
mod ai_providers;
mod chunking;
mod client;
mod config;
mod qdrant;
mod tags;
mod types;
mod vault;

use crate::client::{read_file_async, IngestClient};
use crate::config::load_config;
use crate::tags::extract_tags;
use crate::types::{IngestConfig, IngestResult, IngestStats, TagIngestResult, VaultFile};
use crate::vault::discover_files;

use anyhow::Result;
use colored::*;
use std::collections::HashMap;
use std::io::{self, Write};
use std::time::{Duration, Instant};

// =============================================================================
// Main Entry Point
// =============================================================================

/// Main entry point using Tokio async runtime.
///
/// The #[tokio::main] macro transforms this async fn into a regular fn
/// that sets up the Tokio runtime and blocks on the async code.
///
/// We use the current_thread runtime for sequential processing to ensure
/// stable resource usage with LLM-based chunking.
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    // Load configuration from CLI args, env vars, and prompts
    let (config, skip_confirmation, verbose) = load_config()?;

    // Discover markdown files
    let is_single_file = config.vault_path.is_file();

    if is_single_file {
        println!("\n{}", "Processing single file...".cyan());
    } else {
        println!("\n{}", "Scanning directory...".cyan());
    }

    let files = discover_files(&config.vault_path)?;

    if files.is_empty() {
        println!("{}", "No markdown files found.".yellow());
        return Ok(());
    }

    if is_single_file {
        println!("File: {}\n", files[0].relative_path.green().bold());
    } else {
        println!(
            "Found {} markdown files\n",
            files.len().to_string().green().bold()
        );
    }

    // Dry run - just list files
    if config.dry_run {
        println!("{}", "Files to be ingested:".cyan());
        for file in &files {
            println!("  {} {}", "•".dimmed(), file.relative_path);
        }
        return Ok(());
    }

    // Confirm before proceeding (unless --yes flag is set)
    if !skip_confirmation {
        if !prompt_confirmation(files.len())? {
            println!("{}", "Aborted.".yellow());
            return Ok(());
        }
    }

    // Run the ingestion
    println!("\n{}", "Starting ingestion...".cyan().bold());
    if verbose {
        println!("{}", "(verbose mode: showing debug info)".dimmed());
    }
    let stats = run_sequential_ingestion(&config, files, verbose).await?;

    // Print summary
    print_summary(&stats);

    // Return error exit code if any files failed
    if stats.failed > 0 {
        std::process::exit(1);
    }

    Ok(())
}

// =============================================================================
// User Confirmation
// =============================================================================

/// Prompt the user to confirm before proceeding with ingestion.
///
/// # Arguments
/// * `file_count` - Number of files to be ingested
///
/// # Returns
/// * `Result<bool>` - true if user confirmed, false otherwise
fn prompt_confirmation(file_count: usize) -> Result<bool> {
    print!("Proceed with ingesting {} files? [y/N]: ", file_count);
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;

    Ok(input.trim().eq_ignore_ascii_case("y"))
}

// =============================================================================
// Sequential Processing Engine
// =============================================================================

/// Run sequential ingestion of all files.
///
/// This function processes files one at a time for stable resource usage,
/// especially important when using LLM-based semantic chunking.
///
/// # Arguments
/// * `config` - The ingestion configuration
/// * `files` - List of files to process
/// * `verbose` - Whether to show debug info
///
/// # Returns
/// * `Result<IngestStats>` - Aggregated statistics
async fn run_sequential_ingestion(
    config: &IngestConfig,
    files: Vec<VaultFile>,
    verbose: bool,
) -> Result<IngestStats> {
    let start_time = Instant::now();
    let total_files = files.len();

    // Create the ingestion client with verbose flag
    let client = IngestClient::new(config, verbose)?;

    // Initialize statistics
    let mut stats = IngestStats::new();
    
    // Collect tags across all files for tag indexing
    let mut all_tags: HashMap<String, u32> = HashMap::new();

    // Process files sequentially
    for (index, file) in files.iter().enumerate() {
        // Format counter as "1/100", "2/100", etc.
        let counter = format!("{}/{}", index + 1, total_files);

        // Read file to extract tags before processing
        if let Ok(content) = read_file_async(&file.absolute_path).await {
            let file_tags = extract_tags(&content);
            for tag in file_tags {
                *all_tags.entry(tag).or_insert(0) += 1;
            }
        }

        // Process the file
        let result = process_single_file(&client, file).await;

        // Log result with counter prefix
        log_result(&result, verbose, &counter);

        // Update statistics
        stats.add_result(&result);
    }

    // Ingest tags if not skipped
    if !config.skip_tags && !all_tags.is_empty() {
        let tag_result = client.ingest_tags(all_tags).await;
        log_tag_result(&tag_result, verbose);
    } else if verbose && config.skip_tags {
        println!("\n{} Tag indexing skipped (--skip-tags)", "○".yellow());
    }

    // Record total duration
    stats.total_duration = start_time.elapsed();

    Ok(stats)
}

/// Process a single file: read, extract tags, and ingest directly.
///
/// This function handles all the work for processing one markdown file:
/// - LLM-based semantic chunking
/// - Generating embeddings via Ollama
/// - Upserting to Qdrant
///
/// # Arguments
/// * `client` - The ingestion client
/// * `file` - The file to process
///
/// # Returns
/// * `IngestResult` - Success, failure, or skipped
async fn process_single_file(client: &IngestClient, file: &VaultFile) -> IngestResult {
    // Read file content
    let content = match read_file_async(&file.absolute_path).await {
        Ok(content) => content,
        Err(e) => {
            return IngestResult::Failure {
                file: file.relative_path.clone(),
                error: format!("Failed to read file: {}", e),
                duration: Duration::ZERO,
            };
        }
    };

    // Skip empty files
    if content.trim().is_empty() {
        return IngestResult::Skipped {
            file: file.relative_path.clone(),
            reason: "File is empty".to_string(),
        };
    }

    // Capture file size in bytes before moving content
    let file_size_bytes = content.len() as u64;

    // Extract tags from content
    let tags = extract_tags(&content);

    // Ingest directly (chunk, embed, upsert to Qdrant)
    client
        .ingest_file(file.relative_path.clone(), content, tags, file_size_bytes)
        .await
}

// =============================================================================
// Output and Logging
// =============================================================================

/// Log the result of processing a single file.
///
/// Output format: `1/100 file.md (X.XX MB) - N chunks (Yms)`
///
/// # Arguments
/// * `result` - The ingestion result
/// * `verbose` - Whether to show debug info (content size, chunk size config)
/// * `counter` - Progress counter string (e.g., "1/100")
fn log_result(result: &IngestResult, verbose: bool, counter: &str) {
    match result {
        IngestResult::Success {
            file,
            chunks,
            chunks_deleted,
            duration,
            debug,
            file_size_bytes,
        } => {
            // Format file size in MB
            let size_mb = *file_size_bytes as f64 / 1_000_000.0;

            // Show chunk count, with replacement info if applicable
            let chunks_info = if *chunks_deleted > 0 {
                format!("{} chunks (replaced {})", chunks, chunks_deleted)
            } else {
                format!("{} chunks", chunks)
            };

            // Build debug info string if verbose mode is enabled
            let debug_info = if verbose {
                if let Some(d) = debug {
                    format!(
                        " [content: {} chars, chunk size: {} chars]",
                        d.content_size, d.chunk_size
                    )
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            println!(
                "{} {} ({:.2} MB) - {} ({:.0}ms){}",
                counter.dimmed(),
                file,
                size_mb,
                chunks_info.dimmed(),
                duration.as_millis(),
                debug_info.dimmed()
            );
        }
        IngestResult::Failure {
            file,
            error,
            duration,
        } => {
            println!(
                "{} {} {} - {} ({:.0}ms)",
                counter.dimmed(),
                "✗".red(),
                file,
                error.red(),
                duration.as_millis()
            );
        }
        IngestResult::Skipped { file, reason } => {
            println!(
                "{} {} {} - {}",
                counter.dimmed(),
                "○".yellow(),
                file,
                reason.dimmed()
            );
        }
    }
}

/// Log the result of tag ingestion.
fn log_tag_result(result: &TagIngestResult, verbose: bool) {
    match result {
        TagIngestResult::Success { tags_count, duration } => {
            println!(
                "\n{} {} tags indexed ({:.0}ms)",
                "✓".green(),
                tags_count,
                duration.as_millis()
            );
        }
        TagIngestResult::Failure { error, duration } => {
            println!(
                "\n{} Tag indexing failed: {} ({:.0}ms)",
                "✗".red(),
                error.red(),
                duration.as_millis()
            );
        }
        TagIngestResult::Skipped { reason } => {
            if verbose {
                println!("\n{} Tags skipped: {}", "○".yellow(), reason.dimmed());
            }
        }
    }
}

/// Print the final summary statistics.
fn print_summary(stats: &IngestStats) {
    println!("\n{}", "═".repeat(60).cyan());
    println!("{}", "INGESTION COMPLETE".cyan().bold());
    println!("{}", "═".repeat(60).cyan());

    println!(
        "Files processed: {}",
        stats.total_files.to_string().bold()
    );
    println!(
        "  {} Successful:    {}",
        "✓".green(),
        stats.successful.to_string().green()
    );
    println!(
        "  {} Failed:        {}",
        "✗".red(),
        if stats.failed > 0 {
            stats.failed.to_string().red()
        } else {
            stats.failed.to_string().normal()
        }
    );
    println!(
        "  {} Skipped:       {}",
        "○".yellow(),
        stats.skipped.to_string().yellow()
    );

    println!();
    println!("Total chunks:    {}", stats.total_chunks.to_string().bold());
    println!(
        "Chunks replaced: {}",
        stats.total_deleted.to_string().bold()
    );

    println!();
    println!(
        "Total time:      {:.1}s",
        stats.total_duration.as_secs_f64()
    );

    if stats.total_files > 0 {
        let avg_ms = stats.total_duration.as_millis() as f64 / stats.total_files as f64;
        println!("Avg time/file:   {:.0}ms", avg_ms);

        let files_per_sec = stats.total_files as f64 / stats.total_duration.as_secs_f64();
        println!("Throughput:      {:.1} files/sec", files_per_sec);
    }
}
