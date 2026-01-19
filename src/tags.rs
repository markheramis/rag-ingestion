// =============================================================================
// tags.rs - Tag Extraction from Markdown Content
// =============================================================================
//
// This module handles extracting tags from Obsidian markdown files.
// Tags can appear in two formats:
//
// 1. YAML Frontmatter:
//    ---
//    tags:
//      - rust
//      - programming
//    ---
//
//    or: tags: [rust, programming]
//
// 2. Inline Hashtags:
//    This is about #rust and #programming
//
// Key Rust concepts demonstrated:
// - Regular expressions with the regex crate
// - String slicing and manipulation
// - HashSet for deduplication
// - Iterator chains for data transformation
// =============================================================================

use regex::Regex;
use std::collections::HashSet;

// =============================================================================
// Constants
// =============================================================================

/// Default tag to use when no tags are found in a file.
/// This ensures every document has at least one tag for filtering.
const DEFAULT_TAG: &str = "vault";

// =============================================================================
// Public Functions
// =============================================================================

/// Extract all tags from markdown content.
///
/// This function looks for tags in both YAML frontmatter and inline hashtags.
/// Tags are deduplicated and returned as a sorted vector.
///
/// # Arguments
/// * `content` - The full markdown file content
///
/// # Returns
/// * `Vec<String>` - List of unique tags (never empty, includes default if none found)
///
/// # Example
/// ```rust
/// let content = "---\ntags: [rust]\n---\n\n# Hello #world";
/// let tags = extract_tags(content);
/// assert!(tags.contains(&"rust".to_string()));
/// assert!(tags.contains(&"world".to_string()));
/// ```
pub fn extract_tags(content: &str) -> Vec<String> {
    // Use a HashSet to automatically deduplicate tags
    let mut tags: HashSet<String> = HashSet::new();

    // Extract tags from YAML frontmatter (if present)
    if let Some(frontmatter_tags) = extract_frontmatter_tags(content) {
        tags.extend(frontmatter_tags);
    }

    // Extract inline hashtags from the content
    let inline_tags = extract_inline_hashtags(content);
    tags.extend(inline_tags);

    // If no tags were found, add the default tag
    if tags.is_empty() {
        tags.insert(DEFAULT_TAG.to_string());
    }

    // Convert to a sorted vector for consistent output
    let mut tags_vec: Vec<String> = tags.into_iter().collect();
    tags_vec.sort();
    tags_vec
}

// =============================================================================
// Frontmatter Parsing
// =============================================================================

/// Extract tags from YAML frontmatter.
///
/// YAML frontmatter is a block at the start of a markdown file delimited by `---`.
/// This function supports two tag formats:
///
/// List format:
/// ```yaml
/// tags:
///   - tag1
///   - tag2
/// ```
///
/// Array format:
/// ```yaml
/// tags: [tag1, tag2]
/// ```
///
/// # Arguments
/// * `content` - The full markdown content
///
/// # Returns
/// * `Option<Vec<String>>` - Tags if frontmatter exists and contains tags
fn extract_frontmatter_tags(content: &str) -> Option<Vec<String>> {
    // Check if content starts with YAML frontmatter delimiter
    if !content.starts_with("---") {
        return None;
    }

    // Find the closing delimiter
    // Start searching after the opening "---" (index 3)
    let end_index = content[3..].find("---")?;
    
    // Extract the frontmatter content (between the delimiters)
    let frontmatter = &content[3..3 + end_index];

    // Parse tags from the frontmatter
    let mut tags = Vec::new();
    let mut in_tags_section = false;

    for line in frontmatter.lines() {
        let trimmed = line.trim();

        // Check if this line starts the tags section
        if trimmed.starts_with("tags:") {
            in_tags_section = true;

            // Check for inline array format: tags: [tag1, tag2]
            if let Some(array_start) = trimmed.find('[') {
                if let Some(array_end) = trimmed.find(']') {
                    let array_content = &trimmed[array_start + 1..array_end];
                    
                    // Parse comma-separated tags
                    for tag in array_content.split(',') {
                        let cleaned = clean_tag(tag);
                        if !cleaned.is_empty() {
                            tags.push(cleaned);
                        }
                    }
                }
                // After inline array, tags section is complete
                in_tags_section = false;
            }
            continue;
        }

        // If we're in the tags section, look for list items
        if in_tags_section {
            // List items start with "- " or "  - "
            if trimmed.starts_with('-') {
                // Extract the tag value after the dash
                let tag_value = trimmed.trim_start_matches('-').trim();
                let cleaned = clean_tag(tag_value);
                if !cleaned.is_empty() {
                    tags.push(cleaned);
                }
            } else if !trimmed.is_empty() && !trimmed.starts_with('#') {
                // Non-empty, non-list line means we've left the tags section
                // (unless it's a YAML comment starting with #)
                in_tags_section = false;
            }
        }
    }

    if tags.is_empty() {
        None
    } else {
        Some(tags)
    }
}

// =============================================================================
// Inline Hashtag Extraction
// =============================================================================

/// Extract inline hashtags from markdown content.
///
/// Hashtags are words starting with `#` that:
/// - Start with a letter (not a number)
/// - Can contain letters, numbers, underscores, and hyphens
/// - Are preceded by whitespace or start of line
///
/// This avoids matching:
/// - Markdown headers (## Header)
/// - Code blocks containing # comments
/// - HTML color codes (#ff0000)
///
/// # Arguments
/// * `content` - The markdown content
///
/// # Returns
/// * `Vec<String>` - List of hashtags (without the # prefix)
fn extract_inline_hashtags(content: &str) -> Vec<String> {
    // Regex pattern explanation:
    // (?:^|\s)  - Either start of string or whitespace (non-capturing group)
    // #         - Literal hashtag character
    // ([a-zA-Z] - First char must be a letter (start capture group)
    // [a-zA-Z0-9_-]*) - Followed by letters, numbers, underscores, or hyphens
    //
    // The `lazy_static` pattern would be more efficient for repeated calls,
    // but for simplicity we create the regex inline here.
    let hashtag_pattern = Regex::new(r"(?:^|\s)#([a-zA-Z][a-zA-Z0-9_-]*)").unwrap();

    // Find all matches and extract the captured group (tag without #)
    hashtag_pattern
        .captures_iter(content)
        .filter_map(|cap| {
            // Group 1 is the tag name without the #
            cap.get(1).map(|m| m.as_str().to_lowercase())
        })
        .collect()
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Clean a tag value by removing quotes and whitespace.
///
/// YAML values might be quoted: "tag name" or 'tag name'
/// This function normalizes them to plain strings.
///
/// # Arguments
/// * `tag` - The raw tag string from YAML
///
/// # Returns
/// * `String` - Cleaned tag value (lowercase)
fn clean_tag(tag: &str) -> String {
    tag.trim()
        // Remove surrounding quotes (single or double)
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        // Convert to lowercase for consistency
        .to_lowercase()
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_inline_hashtags() {
        let content = "This is about #rust and #programming.";
        let tags = extract_inline_hashtags(content);
        
        assert!(tags.contains(&"rust".to_string()));
        assert!(tags.contains(&"programming".to_string()));
    }

    #[test]
    fn test_no_headers_matched() {
        // Markdown headers should not be matched as tags
        let content = "## This is a header\n\nSome content with #actual-tag";
        let tags = extract_inline_hashtags(content);
        
        assert!(!tags.contains(&"this".to_string()));
        assert!(tags.contains(&"actual-tag".to_string()));
    }

    #[test]
    fn test_frontmatter_array_format() {
        let content = "---\ntags: [rust, web-dev]\n---\n\n# Content";
        let tags = extract_frontmatter_tags(content);
        
        assert!(tags.is_some());
        let tags = tags.unwrap();
        assert!(tags.contains(&"rust".to_string()));
        assert!(tags.contains(&"web-dev".to_string()));
    }

    #[test]
    fn test_frontmatter_list_format() {
        let content = "---\ntags:\n  - rust\n  - programming\n---\n\n# Content";
        let tags = extract_frontmatter_tags(content);
        
        assert!(tags.is_some());
        let tags = tags.unwrap();
        assert!(tags.contains(&"rust".to_string()));
        assert!(tags.contains(&"programming".to_string()));
    }

    #[test]
    fn test_no_frontmatter() {
        let content = "# Just a header\n\nSome content";
        let tags = extract_frontmatter_tags(content);
        
        assert!(tags.is_none());
    }

    #[test]
    fn test_default_tag_when_empty() {
        let content = "# No tags here\n\nJust plain content.";
        let tags = extract_tags(content);
        
        assert_eq!(tags, vec!["vault".to_string()]);
    }

    #[test]
    fn test_clean_tag() {
        assert_eq!(clean_tag("  rust  "), "rust");
        assert_eq!(clean_tag("\"quoted\""), "quoted");
        assert_eq!(clean_tag("'single'"), "single");
        assert_eq!(clean_tag("UPPERCASE"), "uppercase");
    }
}

