// =============================================================================
// ollama/mod.rs - Ollama Provider Module
// =============================================================================
//
// This module exports Ollama implementations for LLM and Embedding providers.
// =============================================================================

mod embedding;
mod llm;

pub use embedding::OllamaEmbeddingProvider;
pub use llm::OllamaLlmProvider;
