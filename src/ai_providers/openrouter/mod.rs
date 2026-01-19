// =============================================================================
// openrouter/mod.rs - OpenRouter Provider Module
// =============================================================================
//
// This module exports OpenRouter implementations for LLM and Embedding providers.
// =============================================================================

mod embedding;
mod llm;

pub use embedding::OpenRouterEmbeddingProvider;
pub use llm::OpenRouterLlmProvider;
