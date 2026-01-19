// =============================================================================
// chunking.rs - Text Chunking with LLM-Based Semantic Analysis
// =============================================================================
//
// This module handles splitting markdown content into chunks using LLM-based
// semantic analysis for better context preservation in RAG systems.
//
// Key concepts:
// - LLM-based semantic chunking (returns actual text, not boundaries)
// - Fallback to fixed-size chunking if LLM fails
// - Sentence boundary detection for natural breaks
// - Overlap between chunks to preserve context
// - Configurable chunk size and overlap
// =============================================================================

use crate::ai_providers::{ChunkAnalysis, LlmProvider};
use anyhow::Result;
use colored::*;

/// Configuration for text chunking.
#[derive(Debug, Clone)]
pub struct ChunkConfig {
    /// Maximum chunk size in characters (approximately 500 tokens)
    pub chunk_size: usize,
    
    /// Overlap size in characters (approximately 50 tokens)
    pub overlap: usize,
    
    /// Hard maximum chunk size in characters.
    /// Chunks larger than this will be split regardless of semantic boundaries.
    /// Set to fit within embedding model context (~8K tokens = ~32K chars for nomic-embed-text)
    pub max_chunk_size: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            chunk_size: 2000,      // ~500 tokens - target size
            overlap: 200,         // ~50 tokens
            max_chunk_size: 6000, // ~1500 tokens - hard limit (safe for 8K context)
        }
    }
}

/// Represents a single chunk of text.
#[derive(Debug, Clone)]
pub struct Chunk {
    /// The chunk text content
    pub text: String,
    
    /// The index of this chunk (0-based)
    pub index: usize,
    
    /// Total number of chunks for this document
    pub total: usize,
}

/// Result of the chunking operation, including debug info.
#[derive(Debug)]
pub struct ChunkingResult {
    /// The chunks created
    pub chunks: Vec<Chunk>,
    /// Raw LLM response (if LLM was used, for verbose output)
    pub raw_llm_response: Option<String>,
    /// Whether fallback chunking was used
    pub used_fallback: bool,
}

/// Find the nearest valid UTF-8 character boundary at or before the given byte index.
///
/// This is necessary because Rust strings are UTF-8 encoded, and slicing at an
/// arbitrary byte index can panic if it's in the middle of a multi-byte character.
///
/// # Arguments
/// * `text` - The text to check
/// * `index` - The desired byte index
///
/// # Returns
/// * `usize` - The nearest valid char boundary at or before index
fn floor_char_boundary(text: &str, index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    // Walk backwards until we find a valid char boundary
    let mut i = index;
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Find the nearest valid UTF-8 character boundary at or after the given byte index.
///
/// # Arguments
/// * `text` - The text to check
/// * `index` - The desired byte index
///
/// # Returns
/// * `usize` - The nearest valid char boundary at or after index
fn ceil_char_boundary(text: &str, index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    let mut i = index;
    while i < text.len() && !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Split text into chunks with overlap and sentence boundary detection.
///
/// This function:
/// 1. Splits text into chunks of approximately `chunk_size` characters
/// 2. Tries to break at sentence boundaries for natural splits
/// 3. Adds overlap between chunks to preserve context
///
/// # Arguments
/// * `text` - The text to chunk
/// * `config` - Chunking configuration
///
/// # Returns
/// * `Vec<Chunk>` - Vector of chunks with metadata
pub fn chunk_text(text: &str, config: &ChunkConfig) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut start_index = 0;
    let mut chunk_index = 0;
    
    while start_index < text.len() {
        let mut end_index = floor_char_boundary(text, start_index + config.chunk_size);
        
        // If not at the end, try to break at a sentence boundary
        if end_index < text.len() {
            // Look for sentence ending within last 200 chars of chunk
            let search_start = floor_char_boundary(text, start_index.max(end_index.saturating_sub(200)));
            let safe_end = floor_char_boundary(text, end_index.min(text.len()));
            let search_text = &text[search_start..safe_end];
            
            // Find last sentence boundary (. ! ? followed by space or newline)
            if let Some(sentence_end) = find_sentence_boundary(search_text) {
                end_index = ceil_char_boundary(text, search_start + sentence_end + 2); // Include punctuation and space
            }
        } else {
            end_index = text.len();
        }
        
        // Ensure end_index is on a char boundary
        end_index = floor_char_boundary(text, end_index);
        
        let chunk_text = text[start_index..end_index].trim();
        
        if !chunk_text.is_empty() {
            chunks.push(Chunk {
                text: chunk_text.to_string(),
                index: chunk_index,
                total: 0, // Will be updated after loop
            });
            chunk_index += 1;
        }
        
        // Move start position with overlap, ensuring valid char boundary
        start_index = ceil_char_boundary(text, end_index.saturating_sub(config.overlap));
        
        // Prevent infinite loop for very small content
        if start_index >= text.len().saturating_sub(config.overlap) {
            break;
        }
    }
    
    // Update total count in all chunks
    let total = chunks.len();
    for chunk in &mut chunks {
        chunk.total = total;
    }
    
    chunks
}

// =============================================================================
// LLM-Based Chunking
// =============================================================================

/// Split text into chunks using LLM-based semantic analysis.
///
/// This function uses an LLM to analyze the document and split it into
/// semantic chunks that preserve meaning and context. If the LLM fails
/// or doesn't cover enough of the content, it falls back to fixed-size chunking.
///
/// All chunks are validated to ensure they don't exceed max_chunk_size.
/// Oversized chunks are re-split using fixed-size chunking.
///
/// # Arguments
/// * `text` - The text to chunk
/// * `config` - Chunking configuration
/// * `llm_provider` - LLM provider for semantic analysis
///
/// # Returns
/// * `Result<ChunkingResult>` - Chunking result with chunks and debug info
pub async fn chunk_text_with_llm(
    text: &str,
    config: &ChunkConfig,
    llm_provider: &dyn LlmProvider,
) -> Result<ChunkingResult> {
    // Try LLM-based chunking first
    let (mut chunks, raw_llm_response, used_fallback) = match llm_provider.analyze_chunks(text, config.chunk_size).await {
        Ok(result) => {
            let llm_chunks = create_chunks_from_analysis(result.analysis);
            
            if llm_chunks.is_empty() {
                // LLM returned empty chunks, fall back to fixed-size
                eprintln!(
                    "  {} LLM returned empty chunks, using fixed-size chunking",
                    "⚠".yellow()
                );
                (chunk_text(text, config), Some(result.raw_response), true)
            } else if !validate_chunk_coverage(&llm_chunks, text.len()) {
                // LLM chunks don't cover enough of the document
                // This happens when the LLM truncates its output
                let total_chunk_chars: usize = llm_chunks.iter().map(|c| c.text.len()).sum();
                let coverage = (total_chunk_chars as f64 / text.len() as f64) * 100.0;
                eprintln!(
                    "  {} LLM chunks only cover {:.1}% of content ({} of {} chars), using fixed-size chunking",
                    "⚠".yellow(),
                    coverage,
                    total_chunk_chars,
                    text.len()
                );
                (chunk_text(text, config), Some(result.raw_response), true)
            } else {
                (llm_chunks, Some(result.raw_response), false)
            }
        }
        Err(e) => {
            // LLM failed, fall back to fixed-size chunking
            eprintln!(
                "  {} LLM chunking failed ({}), using fixed-size chunking",
                "⚠".yellow(),
                e
            );
            (chunk_text(text, config), None, true)
        }
    };
    
    // Validate and split any oversized chunks
    chunks = validate_and_split_chunks(chunks, config);
    
    Ok(ChunkingResult {
        chunks,
        raw_llm_response,
        used_fallback,
    })
}

/// Validate chunks and split any that exceed max_chunk_size.
///
/// This ensures all chunks fit within the embedding model's context window.
///
/// # Arguments
/// * `chunks` - Vector of chunks to validate
/// * `config` - Chunking configuration with max_chunk_size
///
/// # Returns
/// * `Vec<Chunk>` - Vector of validated chunks (oversized ones are split)
fn validate_and_split_chunks(chunks: Vec<Chunk>, config: &ChunkConfig) -> Vec<Chunk> {
    let mut validated_chunks = Vec::new();
    
    for chunk in chunks {
        if chunk.text.len() <= config.max_chunk_size {
            // Chunk is within limits
            validated_chunks.push(chunk);
        } else {
            // Chunk exceeds max size, split it using fixed-size chunking
            eprintln!(
                "  {} Chunk {} is too large ({} chars > {} max), splitting...",
                "⚠".yellow(),
                chunk.index,
                chunk.text.len(),
                config.max_chunk_size
            );
            
            let sub_chunks = chunk_text(&chunk.text, config);
            for sub_chunk in sub_chunks {
                validated_chunks.push(Chunk {
                    text: sub_chunk.text,
                    index: 0, // Will be updated below
                    total: 0,
                });
            }
        }
    }
    
    // Re-index all chunks and set total
    let total = validated_chunks.len();
    for (i, chunk) in validated_chunks.iter_mut().enumerate() {
        chunk.index = i;
        chunk.total = total;
    }
    
    validated_chunks
}

/// Create chunks from LLM analysis (text array).
///
/// # Arguments
/// * `analysis` - The chunk analysis from LLM containing text arrays
///
/// # Returns
/// * `Vec<Chunk>` - Vector of chunks created from the analysis
fn create_chunks_from_analysis(analysis: ChunkAnalysis) -> Vec<Chunk> {
    let total = analysis.chunks.len();
    
    analysis
        .chunks
        .into_iter()
        .enumerate()
        .filter_map(|(index, chunk_text)| {
            let trimmed = chunk_text.trim();
            
            if trimmed.is_empty() {
                return None;
            }
            
            Some(Chunk {
                text: trimmed.to_string(),
                index,
                total,
            })
        })
        .collect()
}

/// Check if chunks cover a reasonable portion of the original text.
/// Returns true if chunks cover at least MIN_COVERAGE_RATIO of the original text.
///
/// # Arguments
/// * `chunks` - The chunks to validate
/// * `original_length` - Length of the original text
///
/// # Returns
/// * `bool` - true if coverage is acceptable
fn validate_chunk_coverage(chunks: &[Chunk], original_length: usize) -> bool {
    const MIN_COVERAGE_RATIO: f64 = 0.5; // Chunks should cover at least 50% of content
    
    if original_length == 0 {
        return true;
    }
    
    let total_chunk_chars: usize = chunks.iter().map(|c| c.text.len()).sum();
    let coverage = total_chunk_chars as f64 / original_length as f64;
    
    coverage >= MIN_COVERAGE_RATIO
}

// =============================================================================
// Fixed-Size Chunking (Fallback)
// =============================================================================

/// Find the last sentence boundary in the given text.
///
/// Looks for patterns like ". ", "! ", "? " followed by uppercase or end of text.
///
/// # Arguments
/// * `text` - Text to search in
///
/// # Returns
/// * `Option<usize>` - Index of sentence boundary, or None if not found
fn find_sentence_boundary(text: &str) -> Option<usize> {
    // Find sentence endings (. ! ?) followed by whitespace
    // We manually check for uppercase or end after the match since regex crate
    // doesn't support look-ahead assertions
    let mut last_boundary = None;
    
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?') {
            // Check if followed by whitespace
            if let Some(next_char) = text[i + c.len_utf8()..].chars().next() {
                if next_char.is_whitespace() {
                    // Check if followed by uppercase letter or end of text
                    let after_whitespace = text[i + c.len_utf8()..].trim_start();
                    if after_whitespace.is_empty() 
                        || after_whitespace.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                    {
                        last_boundary = Some(i);
                    }
                }
            }
        }
    }
    
    last_boundary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunking_basic() {
        let config = ChunkConfig::default();
        let text = "A".repeat(5000);
        let chunks = chunk_text(&text, &config);
        
        assert!(!chunks.is_empty());
        assert!(chunks.len() > 1);
        
        // Check that all chunks have correct total
        for chunk in &chunks {
            assert_eq!(chunk.total, chunks.len());
        }
    }
    
    #[test]
    fn test_chunking_small_text() {
        let config = ChunkConfig::default();
        let text = "This is a short text.";
        let chunks = chunk_text(&text, &config);
        
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[0].total, 1);
    }
    
    #[test]
    fn test_chunking_empty() {
        let config = ChunkConfig::default();
        let text = "";
        let chunks = chunk_text(text, &config);
        
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_create_chunks_from_analysis() {
        let analysis = ChunkAnalysis {
            chunks: vec![
                "First chunk content.".to_string(),
                "Second chunk content.".to_string(),
                "Third chunk content.".to_string(),
            ],
        };
        
        let chunks = create_chunks_from_analysis(analysis);
        
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].text, "First chunk content.");
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[0].total, 3);
        assert_eq!(chunks[1].text, "Second chunk content.");
        assert_eq!(chunks[1].index, 1);
        assert_eq!(chunks[2].text, "Third chunk content.");
        assert_eq!(chunks[2].index, 2);
    }

    #[test]
    fn test_create_chunks_filters_empty() {
        let analysis = ChunkAnalysis {
            chunks: vec![
                "First chunk.".to_string(),
                "   ".to_string(), // Empty after trim
                "Third chunk.".to_string(),
            ],
        };
        
        let chunks = create_chunks_from_analysis(analysis);
        
        // Should only have 2 chunks (empty one filtered out)
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "First chunk.");
        assert_eq!(chunks[1].text, "Third chunk.");
        // Indices should be re-assigned based on filtered list
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[1].index, 1);
    }
}
