// =============================================================================
// types.rs - Data Structures and Type Definitions
// =============================================================================
//
// This module contains all the data structures used throughout the application.
// Separating types into their own module makes the codebase more organized and
// allows other modules to import only what they need.
//
// Key concepts demonstrated:
// - Struct definitions with documentation
// - Serde derive macros for JSON serialization
// - Rust's ownership model with String vs &str
// =============================================================================

use crate::ai_providers::AiProvider;
use std::path::PathBuf;
use std::time::Duration;

// =============================================================================
// Debug and Result Types
// =============================================================================

/// Debug information included in successful ingestion results.
/// Contains content size and chunk configuration for debugging.
#[derive(Debug, Clone, Default)]
pub struct DebugInfo {
    /// Total size of the content in characters
    pub content_size: u32,

    /// Configured chunk size in characters
    pub chunk_size: u32,
}

// =============================================================================
// Application Result Types
// =============================================================================

/// The result of processing a single markdown file.
///
/// This enum uses Rust's powerful algebraic data types to represent
/// either a successful ingestion or a failure with details.
///
/// # Example Usage
/// ```rust
/// match result {
///     IngestResult::Success { file, chunks, .. } => {
///         println!("Ingested {} with {} chunks", file, chunks);
///     }
///     IngestResult::Failure { file, error } => {
///         eprintln!("Failed to ingest {}: {}", file, error);
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub enum IngestResult {
    /// Successful ingestion with metadata
    Success {
        /// Relative file path
        file: String,
        /// Number of chunks processed
        chunks: u32,
        /// Number of old chunks deleted
        chunks_deleted: u32,
        /// Time taken for this file
        duration: Duration,
        /// Debug info (content size, chunk size config)
        debug: Option<DebugInfo>,
        /// File size in bytes (for display purposes)
        file_size_bytes: u64,
    },

    /// Failed ingestion with error details
    Failure {
        /// Relative file path
        file: String,
        /// Human-readable error message
        error: String,
        /// Time taken before failure
        duration: Duration,
    },

    /// File was skipped (e.g., empty file)
    Skipped {
        /// Relative file path
        file: String,
        /// Reason for skipping
        reason: String,
    },
}

/// The result of ingesting tags into the vector database.
#[derive(Debug, Clone)]
pub enum TagIngestResult {
    /// Successful tag ingestion
    Success {
        /// Number of tags upserted
        tags_count: u32,
        /// Time taken for tag ingestion
        duration: Duration,
    },

    /// Failed tag ingestion
    Failure {
        /// Human-readable error message
        error: String,
        /// Time taken before failure
        duration: Duration,
    },

    /// Tag ingestion was skipped (no tags to ingest)
    Skipped {
        /// Reason for skipping
        reason: String,
    },
}


// =============================================================================
// Configuration Types
// =============================================================================

/// Configuration for the ingestion process.
///
/// This struct holds all the settings needed to run the ingestion,
/// including paths, endpoints, and behavioral options.
#[derive(Debug, Clone)]
pub struct IngestConfig {
    /// Path to the Obsidian vault root directory
    pub vault_path: PathBuf,

    /// Ollama API base URL
    /// Example: "http://host.docker.internal:11434"
    pub ollama_url: String,

    /// Ollama embedding model name
    /// Example: "nomic-embed-text:v1.5"
    pub ollama_model: String,

    /// Ollama chunking model name (for LLM-based semantic chunking)
    /// Example: "llama3.2:3b"
    pub ollama_chunking_model: String,

    /// Qdrant API base URL
    /// Example: "http://qdrant:6333"
    pub qdrant_url: String,

    /// Qdrant collection name
    /// Example: "vault"
    pub qdrant_collection: String,

    /// HTTP request timeout for each file
    pub timeout: Duration,

    /// If true, only list files without actually ingesting
    pub dry_run: bool,

    // =========================================================================
    // AI Provider Configuration
    // =========================================================================

    /// AI provider for LLM-based semantic chunking
    /// Options: Ollama (default), OpenRouter
    pub llm_provider: AiProvider,

    /// AI provider for embedding generation
    /// Options: Ollama (default), OpenRouter
    pub embedding_provider: AiProvider,

    /// OpenRouter API key (required when using OpenRouter)
    pub openrouter_api_key: Option<String>,

    /// OpenRouter model for LLM chunking
    /// Example: "qwen/qwen-2.5-7b-instruct:free"
    pub openrouter_model: Option<String>,

    /// OpenRouter model for embeddings
    /// Example: "openai/text-embedding-3-small"
    pub openrouter_embedding_model: Option<String>,

    /// OpenRouter embedding dimensions (for dimension reduction)
    /// Set to 768 to match existing Qdrant collection
    pub openrouter_embedding_dimensions: Option<usize>,

    /// Skip tag indexing (don't create tag points for auto-detection)
    pub skip_tags: bool,

    /// Maximum number of retries for transient API errors (5xx, rate limits)
    /// Default: 5
    pub max_retries: u32,
}

// =============================================================================
// File Discovery Types
// =============================================================================

/// Represents a markdown file discovered in the vault.
///
/// Contains both the absolute path (for reading) and relative path
/// (for identification in the vector database).
#[derive(Debug, Clone)]
pub struct VaultFile {
    /// Absolute path to the file on disk
    pub absolute_path: PathBuf,

    /// Path relative to the vault root
    /// This is used as the file identifier in the vector database
    pub relative_path: String,
}

// =============================================================================
// Statistics Types
// =============================================================================

/// Summary statistics for the entire ingestion run.
///
/// Collected after all files have been processed to provide
/// a comprehensive summary to the user.
#[derive(Debug, Default)]
pub struct IngestStats {
    /// Total number of files processed
    pub total_files: usize,

    /// Number of files successfully ingested
    pub successful: usize,

    /// Number of files that failed
    pub failed: usize,

    /// Number of files skipped (empty, etc.)
    pub skipped: usize,

    /// Total number of chunks created across all files
    pub total_chunks: u32,

    /// Total number of old chunks deleted (re-ingestions)
    pub total_deleted: u32,

    /// Total time for the entire ingestion run
    pub total_duration: Duration,
}

impl IngestStats {
    /// Create a new empty stats instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a result to the statistics.
    pub fn add_result(&mut self, result: &IngestResult) {
        self.total_files += 1;

        match result {
            IngestResult::Success {
                chunks,
                chunks_deleted,
                ..
            } => {
                self.successful += 1;
                self.total_chunks += chunks;
                self.total_deleted += chunks_deleted;
            }
            IngestResult::Failure { .. } => {
                self.failed += 1;
            }
            IngestResult::Skipped { .. } => {
                self.skipped += 1;
            }
        }
    }
}

