// =============================================================================
// traits.rs - Common AI Provider Trait Definitions
// =============================================================================
//
// This module defines the common interfaces for AI providers (LLM and Embedding).
// Implementations for Ollama and OpenRouter can be found in their respective modules.
//
// Key concepts:
// - Async traits using async_trait macro
// - Dynamic dispatch with Box<dyn Trait>
// - Provider-agnostic interfaces
// =============================================================================

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;

// =============================================================================
// Common Types
// =============================================================================

/// The JSON response structure from LLM chunking.
/// Contains actual chunk text strings instead of boundaries for reliability.
#[derive(Debug, Clone, Deserialize)]
pub struct ChunkAnalysis {
    /// List of chunk text strings identified by the LLM
    pub chunks: Vec<String>,
}

/// Result of chunk analysis including the raw LLM response for debugging.
#[derive(Debug, Clone)]
pub struct ChunkAnalysisResult {
    /// The parsed chunk analysis
    pub analysis: ChunkAnalysis,
    /// The raw LLM response content (for verbose/debug output)
    pub raw_response: String,
}

// =============================================================================
// LLM Provider Trait
// =============================================================================

/// Trait for LLM providers that perform semantic chunking.
///
/// Implementors should:
/// - Accept system and user prompts
/// - Return JSON-formatted chunk analysis
/// - Handle provider-specific authentication and API calls
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Analyze a document and split it into semantic chunks.
    ///
    /// # Arguments
    /// * `text` - The document text to chunk
    /// * `max_chunk_size` - Maximum chunk size in characters (for prompt)
    ///
    /// # Returns
    /// * `Result<ChunkAnalysisResult>` - Analysis with chunks and raw response
    async fn analyze_chunks(
        &self,
        text: &str,
        max_chunk_size: usize,
    ) -> Result<ChunkAnalysisResult>;

    /// Get the provider name for logging/debugging.
    fn provider_name(&self) -> &'static str;
}

// =============================================================================
// Embedding Provider Trait
// =============================================================================

/// Trait for embedding providers that generate vector embeddings.
///
/// Implementors should:
/// - Generate embeddings for text input
/// - Handle provider-specific authentication and API calls
/// - Return consistent vector dimensions
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Generate an embedding vector for the given text.
    ///
    /// # Arguments
    /// * `text` - Text to generate embedding for
    ///
    /// # Returns
    /// * `Result<Vec<f32>>` - Embedding vector or error
    async fn generate_embedding(&self, text: &str) -> Result<Vec<f32>>;

    /// Get the provider name for logging/debugging.
    fn provider_name(&self) -> &'static str;
}

// =============================================================================
// Provider Enum
// =============================================================================

/// Supported AI providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiProvider {
    /// Local Ollama instance
    #[default]
    Ollama,
    /// OpenRouter cloud API
    OpenRouter,
}

impl std::fmt::Display for AiProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AiProvider::Ollama => write!(f, "ollama"),
            AiProvider::OpenRouter => write!(f, "openrouter"),
        }
    }
}

impl std::str::FromStr for AiProvider {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "ollama" => Ok(AiProvider::Ollama),
            "openrouter" => Ok(AiProvider::OpenRouter),
            _ => anyhow::bail!("Unknown AI provider: '{}'. Valid options: ollama, openrouter", s),
        }
    }
}
