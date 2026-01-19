// =============================================================================
// client.rs - Direct RAG Ingestion Client
// =============================================================================
//
// This module provides direct ingestion into the RAG system by:
// - Chunking text content with LLM-based semantic analysis
// - Generating embeddings via configurable providers (Ollama/OpenRouter)
// - Upserting to Qdrant vector database
//
// Key concepts:
// - Async processing with Tokio
// - Provider abstraction via traits
// - Error handling and retries
// - Connection pooling for efficiency
// - Verbose debug output for troubleshooting
// =============================================================================

use crate::ai_providers::{create_embedding_provider, create_llm_provider, EmbeddingProvider, LlmProvider};
use crate::chunking::{chunk_text_with_llm, ChunkConfig};
use crate::qdrant::{PointPayload, QdrantClient, SparseVector};
use crate::types::{IngestConfig, IngestResult, TagIngestResult};
use anyhow::{Context, Result};
use colored::*;
use sha2::{Sha256, Digest};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

// =============================================================================
// Hash Utilities
// =============================================================================

/// Compute SHA256 hash of content for change detection.
///
/// This hash is stored alongside each chunk in Qdrant and used to
/// skip re-processing files that haven't changed.
fn compute_content_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Stop words to filter out from sparse vector generation.
const STOP_WORDS: &[&str] = &[
    "what", "do", "you", "know", "about", "is", "the", "a", "an", "how", "does", "can",
    "tell", "me", "i", "we", "they", "this", "that", "these", "those", "are", "was",
    "were", "been", "have", "has", "had", "will", "would", "could", "should", "may",
    "might", "must", "and", "or", "but", "for", "with", "from", "to", "of", "in", "on",
    "at", "by", "as", "if", "so", "it", "its", "be", "my", "your", "our", "their",
];

/// Generate a sparse vector from text for hybrid search.
///
/// Uses simple BM25-style tokenization with term frequency.
/// The sparse vector contains token hashes as indices and log-scaled TF as values.
/// Indices are guaranteed to be unique (hash collisions are handled by summing values).
///
/// # Arguments
/// * `text` - The text to generate sparse vector from
///
/// # Returns
/// * `SparseVector` - The sparse vector with unique indices and values
fn generate_sparse_vector(text: &str) -> SparseVector {
    let stop_words: std::collections::HashSet<&str> = STOP_WORDS.iter().copied().collect();
    
    // Lowercase the text first to avoid borrowing issues
    let lowercase_text = text.to_lowercase();
    
    // Tokenize: split on non-alphanumeric, filter stop words and short tokens
    let tokens: Vec<&str> = lowercase_text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 2 && !stop_words.contains(*t))
        .collect();
    
    // Count term frequencies
    let mut token_counts: HashMap<&str, u32> = HashMap::new();
    for token in &tokens {
        *token_counts.entry(token).or_insert(0) += 1;
    }
    
    // Convert to sparse vector format with hashed indices
    // Use a HashMap to handle hash collisions (different tokens mapping to same index)
    let mut index_values: HashMap<u32, f32> = HashMap::new();
    
    for (token, count) in token_counts {
        // Simple hash function for token to index mapping (same as n8n workflow)
        let hash: i32 = token.bytes().fold(0i32, |acc, b| {
            acc.wrapping_shl(5).wrapping_sub(acc).wrapping_add(b as i32)
        });
        let index = hash.unsigned_abs() % 100000;
        
        // Log-scaled term frequency as weight
        let value = 1.0 + (count as f32).ln();
        
        // Sum values for colliding indices (handles hash collisions)
        *index_values.entry(index).or_insert(0.0) += value;
    }
    
    // Convert HashMap to separate vectors (Qdrant requires unique indices)
    let mut indices: Vec<u32> = index_values.keys().copied().collect();
    indices.sort_unstable(); // Sort for consistent ordering
    let values: Vec<f32> = indices.iter().map(|idx| index_values[idx]).collect();
    
    SparseVector { indices, values }
}

// =============================================================================
// Ingestion Client
// =============================================================================

/// Client for direct RAG ingestion (chunking, embedding, Qdrant).
///
/// This struct manages the lifecycle of LLM, embedding, and Qdrant clients
/// and orchestrates the ingestion process.
pub struct IngestClient {
    /// Provider for LLM-based chunking
    llm_provider: Arc<dyn LlmProvider>,
    
    /// Provider for generating embeddings
    embedding_provider: Arc<dyn EmbeddingProvider>,
    
    /// Client for Qdrant operations
    qdrant_client: QdrantClient,
    
    /// Chunking configuration
    chunk_config: ChunkConfig,
    
    /// Whether to show verbose debug output
    verbose: bool,
}

impl IngestClient {
    /// Create a new ingestion client with the given configuration.
    ///
    /// # Arguments
    /// * `config` - The ingestion configuration
    /// * `verbose` - Whether to enable verbose debug output
    ///
    /// # Returns
    /// * `Result<Self>` - The configured client or an error
    pub fn new(config: &IngestConfig, verbose: bool) -> Result<Self> {
        let chunk_config = ChunkConfig::default();
        
        // Create providers based on configuration
        let llm_provider = create_llm_provider(config)
            .context("Failed to create LLM provider")?;

        let embedding_provider = create_embedding_provider(config)
            .context("Failed to create embedding provider")?;

        let qdrant_client = QdrantClient::new(
            config.qdrant_url.clone(),
            config.qdrant_collection.clone(),
            config.timeout,
        )
        .context("Failed to create Qdrant client")?;

        if verbose {
            eprintln!(
                "  {} Using {} for LLM chunking",
                "ℹ".blue(),
                llm_provider.provider_name()
            );
            eprintln!(
                "  {} Using {} for embeddings",
                "ℹ".blue(),
                embedding_provider.provider_name()
            );
        }

        Ok(Self {
            llm_provider,
            embedding_provider,
            qdrant_client,
            chunk_config,
            verbose,
        })
    }

    /// Ingest a single file directly into the RAG system.
    ///
    /// This function:
    /// 1. Chunks the content using LLM-based semantic analysis
    /// 2. Generates embeddings for each chunk
    /// 3. Deletes existing points for the file
    /// 4. Upserts new points to Qdrant
    ///
    /// # Arguments
    /// * `file_path` - The relative file path (used as identifier)
    /// * `content` - The markdown content to ingest
    /// * `tags` - Tags extracted from the file
    /// * `file_size_bytes` - Size of the file in bytes (for display)
    ///
    /// # Returns
    /// * `IngestResult` - Success or failure with details
    pub async fn ingest_file(
        &self,
        file_path: String,
        content: String,
        tags: Vec<String>,
        file_size_bytes: u64,
    ) -> IngestResult {
        let start = Instant::now();

        // Step 0: Compute content hash for change detection
        let content_hash = compute_content_hash(&content);
        
        if self.verbose {
            eprintln!(
                "  {} Content hash: {}",
                "▶".blue(),
                &content_hash[..16] // Show first 16 chars of hash
            );
        }

        // Check if file exists in Qdrant with same hash (skip if unchanged)
        match self.qdrant_client.get_file_hash(&file_path).await {
            Ok(Some(existing_hash)) if existing_hash == content_hash => {
                if self.verbose {
                    eprintln!(
                        "  {} File unchanged (hash match), skipping",
                        "⏭".yellow()
                    );
                }
                return IngestResult::Skipped {
                    file: file_path,
                    reason: "File unchanged (hash match)".to_string(),
                };
            }
            Ok(Some(_)) => {
                if self.verbose {
                    eprintln!(
                        "  {} File changed (hash mismatch), re-ingesting",
                        "🔄".blue()
                    );
                }
            }
            Ok(None) => {
                if self.verbose {
                    eprintln!(
                        "  {} New file (not in Qdrant), ingesting",
                        "✨".green()
                    );
                }
            }
            Err(e) => {
                // Log error but continue with ingestion
                if self.verbose {
                    eprintln!(
                        "  {} Could not check existing hash: {}, proceeding with ingestion",
                        "⚠".yellow(),
                        e
                    );
                }
            }
        }

        // Step 1: Chunk the content using LLM-based semantic analysis
        if self.verbose {
            eprintln!(
                "  {} Chunking content ({} chars) via {}...",
                "▶".blue(),
                content.len(),
                self.llm_provider.provider_name()
            );
        }

        let chunking_result = match chunk_text_with_llm(
            &content,
            &self.chunk_config,
            self.llm_provider.as_ref(),
        )
        .await
        {
            Ok(result) => result,
            Err(e) => {
                return IngestResult::Failure {
                    file: file_path,
                    error: format!("Failed to chunk content: {}", e),
                    duration: start.elapsed(),
                };
            }
        };

        // Verbose: Show raw LLM response
        if self.verbose {
            if let Some(raw_response) = &chunking_result.raw_llm_response {
                eprintln!(
                    "  {} Raw LLM response (truncated to 500 chars):",
                    "▶".blue()
                );
                let truncated = if raw_response.len() > 500 {
                    format!("{}...", &raw_response[..500])
                } else {
                    raw_response.clone()
                };
                eprintln!("    {}", truncated.dimmed());
            }

            eprintln!(
                "  {} Fallback chunking used: {}",
                "▶".blue(),
                if chunking_result.used_fallback {
                    "yes".yellow()
                } else {
                    "no".green()
                }
            );
        }

        let chunks = chunking_result.chunks;

        if chunks.is_empty() {
            return IngestResult::Skipped {
                file: file_path,
                reason: "No chunks generated (empty or too small)".to_string(),
            };
        }

        let total_chunks = chunks.len() as u32;

        // Verbose: Show chunk details
        if self.verbose {
            eprintln!("  {} Generated {} chunks:", "▶".blue(), total_chunks);
            for (i, chunk) in chunks.iter().enumerate() {
                // Estimate tokens (~4 chars per token for English)
                let estimated_tokens = chunk.text.len() / 4;

                // Truncate chunk text for display
                let preview = if chunk.text.len() > 100 {
                    format!("{}...", &chunk.text[..100].replace('\n', " "))
                } else {
                    chunk.text.replace('\n', " ")
                };

                eprintln!(
                    "    Chunk {}: {} chars (~{} tokens)",
                    i,
                    chunk.text.len(),
                    estimated_tokens
                );
                eprintln!("      Preview: {}", preview.dimmed());
            }
        }

        // Step 2: Delete existing points for this file
        // If points don't exist, that's fine - we'll just upsert new ones
        let chunks_deleted = match self.qdrant_client.delete_file_points(&file_path).await {
            Ok(count) => count,
            Err(e) => {
                // Log the error but continue - file might not exist yet
                // This is expected when ingesting for the first time or after DB reset
                if self.verbose {
                    eprintln!(
                        "  {} Note: Could not delete existing points (file may not exist yet): {}",
                        "⚠".yellow(),
                        e
                    );
                }
                0 // No chunks were deleted
            }
        };

        // Step 3: Generate embeddings for all chunks
        if self.verbose {
            eprintln!(
                "  {} Generating embeddings for {} chunks via {}...",
                "▶".blue(),
                chunks.len(),
                self.embedding_provider.provider_name()
            );
        }

        let mut embeddings = Vec::with_capacity(chunks.len());
        for (i, chunk) in chunks.iter().enumerate() {
            if self.verbose {
                eprintln!("    Embedding chunk {}/{}...", i + 1, chunks.len());
            }

            match self.embedding_provider.generate_embedding(&chunk.text).await {
                Ok(embedding) => {
                    if self.verbose {
                        eprintln!(
                            "    {} Chunk {} embedded ({} dimensions)",
                            "✓".green(),
                            i,
                            embedding.len()
                        );
                    }
                    embeddings.push(embedding);
                }
                Err(e) => {
                    return IngestResult::Failure {
                        file: file_path.clone(),
                        error: format!(
                            "Failed to generate embedding for chunk {}: {}",
                            chunk.index, e
                        ),
                        duration: start.elapsed(),
                    };
                }
            }
        }

        // Validate that we have embeddings for all chunks
        if embeddings.len() != chunks.len() {
            return IngestResult::Failure {
                file: file_path,
                error: format!(
                    "Mismatch: {} chunks but {} embeddings generated",
                    chunks.len(),
                    embeddings.len()
                ),
                duration: start.elapsed(),
            };
        }

        // Step 4: Prepare points for Qdrant (one point per chunk with dense + sparse vectors)
        let now = chrono::Utc::now().to_rfc3339();
        
        if self.verbose {
            eprintln!(
                "  {} Generating sparse vectors for {} chunks...",
                "▶".blue(),
                chunks.len()
            );
        }
        
        let points: Vec<(Vec<f32>, SparseVector, PointPayload)> = chunks
            .iter()
            .zip(embeddings.iter())
            .map(|(chunk, embedding)| {
                // Generate sparse vector from chunk text for hybrid search
                let sparse_vector = generate_sparse_vector(&chunk.text);
                (
                    embedding.clone(),
                    sparse_vector,
                    PointPayload {
                        point_type: "chunk".to_string(),
                        file: file_path.clone(),
                        chunk_index: chunk.index,
                        text: chunk.text.clone(),
                        tags: tags.clone(),
                        content_hash: content_hash.clone(),
                        indexed_at: now.clone(),
                    },
                )
            })
            .collect();

        // Validate that we have points for all chunks
        if points.len() != chunks.len() {
            return IngestResult::Failure {
                file: file_path,
                error: format!(
                    "Mismatch: {} chunks but {} points prepared",
                    chunks.len(),
                    points.len()
                ),
                duration: start.elapsed(),
            };
        }

        // Step 5: Upsert points to Qdrant
        if self.verbose {
            eprintln!(
                "  {} Upserting {} points to Qdrant...",
                "▶".blue(),
                points.len()
            );
        }

        match self.qdrant_client.upsert_points(points).await {
            Ok(()) => {
                let duration = start.elapsed();
                if self.verbose {
                    eprintln!(
                        "  {} Upsert complete in {:.0}ms",
                        "✓".green(),
                        duration.as_millis()
                    );
                }
                IngestResult::Success {
                    file: file_path,
                    chunks: total_chunks,
                    chunks_deleted: chunks_deleted as u32,
                    duration,
                    debug: Some(crate::types::DebugInfo {
                        content_size: content.len() as u32,
                        chunk_size: self.chunk_config.chunk_size as u32,
                    }),
                    file_size_bytes,
                }
            }
            Err(e) => IngestResult::Failure {
                file: file_path,
                error: format!("Failed to upsert points to Qdrant: {}", e),
                duration: start.elapsed(),
            },
        }
    }

    /// Ingest tags into the vector database.
    ///
    /// This function:
    /// 1. Takes a map of tag names to counts
    /// 2. Generates embeddings for each tag name
    /// 3. Generates sparse vectors for each tag name
    /// 4. Upserts tag points to Qdrant with type: "tag"
    ///
    /// # Arguments
    /// * `tag_counts` - Map of tag name to document count
    ///
    /// # Returns
    /// * `TagIngestResult` - Success or failure with details
    pub async fn ingest_tags(&self, tag_counts: HashMap<String, u32>) -> TagIngestResult {
        let start = Instant::now();

        if tag_counts.is_empty() {
            return TagIngestResult::Skipped {
                reason: "No tags to ingest".to_string(),
            };
        }

        if self.verbose {
            eprintln!(
                "\n{} Ingesting {} unique tags...",
                "▶".blue(),
                tag_counts.len()
            );
        }

        let mut tag_points: Vec<(String, Vec<f32>, SparseVector, u32)> = Vec::new();

        for (tag_name, count) in &tag_counts {
            if self.verbose {
                eprintln!("  {} Embedding tag '{}' (used {} times)...", "▶".blue(), tag_name, count);
            }

            // Generate embedding for the tag name
            match self.embedding_provider.generate_embedding(tag_name).await {
                Ok(embedding) => {
                    // Generate sparse vector for the tag name
                    let sparse_vector = generate_sparse_vector(tag_name);

                    if self.verbose {
                        eprintln!(
                            "    {} Tag '{}' embedded ({} dimensions)",
                            "✓".green(),
                            tag_name,
                            embedding.len()
                        );
                    }

                    tag_points.push((tag_name.clone(), embedding, sparse_vector, *count));
                }
                Err(e) => {
                    return TagIngestResult::Failure {
                        error: format!("Failed to generate embedding for tag '{}': {}", tag_name, e),
                        duration: start.elapsed(),
                    };
                }
            }
        }

        // Upsert all tag points
        if self.verbose {
            eprintln!(
                "  {} Upserting {} tag points to Qdrant...",
                "▶".blue(),
                tag_points.len()
            );
        }

        match self.qdrant_client.upsert_tag_points(tag_points).await {
            Ok(()) => {
                let duration = start.elapsed();
                if self.verbose {
                    eprintln!(
                        "  {} Tag upsert complete in {:.0}ms",
                        "✓".green(),
                        duration.as_millis()
                    );
                }
                TagIngestResult::Success {
                    tags_count: tag_counts.len() as u32,
                    duration,
                }
            }
            Err(e) => TagIngestResult::Failure {
                error: format!("Failed to upsert tags to Qdrant: {}", e),
                duration: start.elapsed(),
            },
        }
    }
}

// =============================================================================
// File Reading Utility
// =============================================================================

/// Read a file's content asynchronously.
pub async fn read_file_async(path: &std::path::Path) -> Result<String> {
    tokio::fs::read_to_string(path)
        .await
        .with_context(|| format!("Failed to read file: {}", path.display()))
}
