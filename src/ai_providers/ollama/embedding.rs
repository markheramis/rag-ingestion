// =============================================================================
// ollama/embedding.rs - Ollama Embedding Provider
// =============================================================================
//
// This module implements the EmbeddingProvider trait for Ollama.
// It uses Ollama's embeddings API to generate vector embeddings.
//
// Key concepts:
// - Async HTTP requests to Ollama embeddings API
// - Connection pooling for efficiency
// =============================================================================

use crate::ai_providers::traits::EmbeddingProvider;
use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

// =============================================================================
// Request/Response Types for Ollama Embeddings API
// =============================================================================

/// Request payload for Ollama embeddings API.
#[derive(Debug, Serialize)]
struct EmbeddingRequest {
    model: String,
    prompt: String,
}

/// Response from Ollama embeddings API.
#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    embedding: Vec<f32>,
}

// =============================================================================
// Ollama Embedding Provider
// =============================================================================

/// Embedding provider implementation for Ollama.
#[derive(Clone)]
pub struct OllamaEmbeddingProvider {
    /// HTTP client for API requests
    http_client: Client,
    
    /// Ollama API base URL
    ollama_url: String,
    
    /// Model name for embeddings
    model: String,
}

impl OllamaEmbeddingProvider {
    /// Create a new Ollama embedding provider.
    ///
    /// # Arguments
    /// * `ollama_url` - Base URL for Ollama API (e.g., "http://localhost:11434")
    /// * `model` - Model name (e.g., "nomic-embed-text:v1.5")
    /// * `timeout` - Request timeout
    ///
    /// # Returns
    /// * `Result<Self>` - Configured provider or error
    pub fn new(ollama_url: String, model: String, timeout: Duration) -> Result<Self> {
        let http_client = Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("Failed to build HTTP client for Ollama embeddings")?;

        Ok(Self {
            http_client,
            ollama_url,
            model,
        })
    }
}

#[async_trait]
impl EmbeddingProvider for OllamaEmbeddingProvider {
    async fn generate_embedding(&self, text: &str) -> Result<Vec<f32>> {
        let url = format!("{}/api/embeddings", self.ollama_url);
        
        let request = EmbeddingRequest {
            model: self.model.clone(),
            prompt: text.to_string(),
        };

        let response = self
            .http_client
            .post(&url)
            .json(&request)
            .send()
            .await
            .context("Failed to send embedding request to Ollama")?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!("Ollama embedding API error {}: {}", status.as_u16(), error_text);
        }

        let embedding_response: EmbeddingResponse = response
            .json()
            .await
            .context("Failed to parse embedding response from Ollama")?;

        Ok(embedding_response.embedding)
    }

    fn provider_name(&self) -> &'static str {
        "Ollama"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Note: These tests require a running Ollama instance
    // They are skipped by default but can be run with: cargo test -- --ignored
    
    #[tokio::test]
    #[ignore]
    async fn test_embedding_generation() {
        let provider = OllamaEmbeddingProvider::new(
            "http://localhost:11434".to_string(),
            "mxbai-embed-large".to_string(),
            Duration::from_secs(60),
        )
        .unwrap();

        let embedding = provider
            .generate_embedding("This is a test sentence.")
            .await
            .unwrap();

        assert!(!embedding.is_empty());
        assert_eq!(embedding.len(), 1024); // mxbai-embed-large produces 1024-dim vectors
    }
}
