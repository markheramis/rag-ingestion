// =============================================================================
// ai_providers/mod.rs - AI Provider Module and Factory
// =============================================================================
//
// This module provides a unified interface for AI providers (Ollama, OpenRouter).
// It exports traits, provider implementations, and factory functions.
//
// Key concepts:
// - Trait-based abstraction for provider-agnostic code
// - Factory pattern for provider instantiation
// - Support for mixed provider usage (e.g., OpenRouter LLM, Ollama embeddings)
// =============================================================================

pub mod ollama;
pub mod openrouter;
pub mod traits;

pub use traits::{AiProvider, ChunkAnalysis, EmbeddingProvider, LlmProvider};

use crate::types::IngestConfig;
use anyhow::{Context, Result};
use std::sync::Arc;


// =============================================================================
// Provider Factory Functions
// =============================================================================

/// Create an LLM provider based on the configuration.
///
/// # Arguments
/// * `config` - The ingestion configuration
///
/// # Returns
/// * `Result<Arc<dyn LlmProvider>>` - The configured LLM provider
pub fn create_llm_provider(config: &IngestConfig) -> Result<Arc<dyn LlmProvider>> {
    match config.llm_provider {
        AiProvider::Ollama => {
            let provider = ollama::OllamaLlmProvider::new(
                config.ollama_url.clone(),
                config.ollama_chunking_model.clone(),
                config.timeout,
            )
            .context("Failed to create Ollama LLM provider")?;
            Ok(Arc::new(provider))
        }
        AiProvider::OpenRouter => {
            let api_key = config
                .openrouter_api_key
                .clone()
                .ok_or_else(|| anyhow::anyhow!("OpenRouter API key is required for LLM provider"))?;

            let provider = openrouter::OpenRouterLlmProvider::new(
                api_key,
                config.openrouter_model.clone(),
                config.timeout,
            )
            .context("Failed to create OpenRouter LLM provider")?;
            Ok(Arc::new(provider))
        }
    }
}

/// Create an embedding provider based on the configuration.
///
/// # Arguments
/// * `config` - The ingestion configuration
///
/// # Returns
/// * `Result<Arc<dyn EmbeddingProvider>>` - The configured embedding provider
pub fn create_embedding_provider(config: &IngestConfig) -> Result<Arc<dyn EmbeddingProvider>> {
    match config.embedding_provider {
        AiProvider::Ollama => {
            let provider = ollama::OllamaEmbeddingProvider::new(
                config.ollama_url.clone(),
                config.ollama_model.clone(),
                config.timeout,
            )
            .context("Failed to create Ollama embedding provider")?;
            Ok(Arc::new(provider))
        }
        AiProvider::OpenRouter => {
            let api_key = config
                .openrouter_api_key
                .clone()
                .ok_or_else(|| {
                    anyhow::anyhow!("OpenRouter API key is required for embedding provider")
                })?;

            // Use 768 dimensions by default to match existing Qdrant collection
            let dimensions = config.openrouter_embedding_dimensions.or(Some(768));

            let provider = openrouter::OpenRouterEmbeddingProvider::new(
                api_key,
                config.openrouter_embedding_model.clone(),
                dimensions,
                config.timeout,
                Some(config.max_retries),
            )
            .context("Failed to create OpenRouter embedding provider")?;
            Ok(Arc::new(provider))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Duration;

    fn create_test_config() -> IngestConfig {
        IngestConfig {
            vault_path: PathBuf::from("/tmp"),
            ollama_url: "http://localhost:11434".to_string(),
            ollama_model: "nomic-embed-text:v1.5".to_string(),
            ollama_chunking_model: "qwen3:8b".to_string(),
            qdrant_url: "http://localhost:6333".to_string(),
            qdrant_collection: "test".to_string(),
            timeout: Duration::from_secs(30),
            dry_run: false,
            llm_provider: AiProvider::Ollama,
            embedding_provider: AiProvider::Ollama,
            openrouter_api_key: None,
            openrouter_model: None,
            openrouter_embedding_model: None,
            openrouter_embedding_dimensions: None,
            skip_tags: false,
            max_retries: 5,
        }
    }

    #[test]
    fn test_create_ollama_llm_provider() {
        let config = create_test_config();
        let provider = create_llm_provider(&config);
        assert!(provider.is_ok());
        assert_eq!(provider.unwrap().provider_name(), "Ollama");
    }

    #[test]
    fn test_create_ollama_embedding_provider() {
        let config = create_test_config();
        let provider = create_embedding_provider(&config);
        assert!(provider.is_ok());
        assert_eq!(provider.unwrap().provider_name(), "Ollama");
    }

    #[test]
    fn test_create_openrouter_llm_provider_requires_api_key() {
        let mut config = create_test_config();
        config.llm_provider = AiProvider::OpenRouter;
        config.openrouter_api_key = None;
        
        let provider = create_llm_provider(&config);
        assert!(provider.is_err());
    }
}
