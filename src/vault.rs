// =============================================================================
// vault.rs - Vault Scanning and File Discovery
// =============================================================================
//
// This module handles discovering markdown files within an Obsidian vault.
// It provides functionality to:
// - Recursively scan directories
// - Filter for .md files only
// - Skip hidden files and directories
// - Calculate relative paths from the vault root
//
// Key Rust concepts demonstrated:
// - The walkdir crate for recursive directory traversal
// - Result and Option handling
// - Path manipulation with std::path
// - Iterator adapters (filter, map, collect)
// =============================================================================

use crate::types::VaultFile;
use anyhow::Result;
use std::path::Path;
use walkdir::WalkDir;

// =============================================================================
// Constants
// =============================================================================

/// File extension to look for
const MARKDOWN_EXTENSION: &str = "md";

/// Directories to always skip during traversal.
/// These are common hidden/system directories in Obsidian vaults.
const SKIP_DIRECTORIES: &[&str] = &[
    ".obsidian",    // Obsidian configuration
    ".git",         // Git version control
    ".trash",       // Obsidian trash
    ".stversions",  // Syncthing versions
    "node_modules", // NPM packages (if using plugins)
];

// =============================================================================
// Public Functions
// =============================================================================

/// Discover markdown files from the given path.
///
/// This function handles two cases:
/// 1. **Single file**: If path is a .md file, returns just that file
/// 2. **Directory**: Recursively walks and returns all .md files
///
/// This dual behavior makes it easy to test with a single file while
/// also supporting bulk ingestion of entire vaults.
///
/// # Arguments
/// * `input_path` - Path to a .md file or a directory
///
/// # Returns
/// * `Result<Vec<VaultFile>>` - List of discovered files, or an error
///
/// # Example
/// ```rust
/// // Single file
/// let files = discover_files(Path::new("/path/to/file.md"))?;
/// assert_eq!(files.len(), 1);
///
/// // Directory
/// let files = discover_files(Path::new("/path/to/vault"))?;
/// println!("Found {} files", files.len());
/// ```
///
/// # Errors
/// Returns an error if:
/// - The path doesn't exist
/// - The file is not a .md file (when given a file)
/// - Permission denied when reading directories
pub fn discover_files(input_path: &Path) -> Result<Vec<VaultFile>> {
    // Check if path exists
    if !input_path.exists() {
        anyhow::bail!("Path does not exist: {}", input_path.display());
    }

    // Handle single file case
    if input_path.is_file() {
        return discover_single_file(input_path);
    }

    // Handle directory case
    discover_directory(input_path)
}

/// Discover a single markdown file.
///
/// # Arguments
/// * `file_path` - Path to the .md file
///
/// # Returns
/// * `Result<Vec<VaultFile>>` - A vector containing just this file
fn discover_single_file(file_path: &Path) -> Result<Vec<VaultFile>> {
    // Verify it's a markdown file
    if !is_markdown_file(file_path) {
        anyhow::bail!(
            "File is not a markdown file (.md): {}",
            file_path.display()
        );
    }

    // Get the file name as the relative path
    let relative_path = file_path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| file_path.to_string_lossy().to_string());

    Ok(vec![VaultFile {
        absolute_path: file_path.to_path_buf(),
        relative_path,
    }])
}

/// Discover all markdown files in a directory (recursive).
///
/// # Arguments
/// * `dir_path` - Path to the directory
///
/// # Returns
/// * `Result<Vec<VaultFile>>` - List of discovered files
fn discover_directory(dir_path: &Path) -> Result<Vec<VaultFile>> {
    // Validate the path is a directory
    if !dir_path.is_dir() {
        anyhow::bail!("Path is not a directory: {}", dir_path.display());
    }

    // Walk the directory tree and collect markdown files
    let files = WalkDir::new(dir_path)
        // Don't follow symbolic links to avoid infinite loops
        .follow_links(false)
        // Process entries as they're discovered
        .into_iter()
        // Filter out entries we can't access (permission errors, etc.)
        // filter_entry is called BEFORE descending into directories,
        // so we can skip entire subtrees efficiently
        .filter_entry(|entry| !should_skip_entry(entry))
        // Convert walkdir errors to our error type
        .filter_map(|entry| entry.ok())
        // Only keep files (not directories)
        .filter(|entry| entry.file_type().is_file())
        // Only keep markdown files
        .filter(|entry| is_markdown_file(entry.path()))
        // Convert to our VaultFile type
        .filter_map(|entry| {
            // Calculate the relative path from the vault root
            let relative_path = entry
                .path()
                .strip_prefix(dir_path)
                .ok()?
                .to_string_lossy()
                // Normalize path separators to forward slashes
                // This ensures consistent paths on Windows and Unix
                .replace('\\', "/");

            Some(VaultFile {
                absolute_path: entry.path().to_path_buf(),
                relative_path,
            })
        })
        .collect();

    Ok(files)
}

// =============================================================================
// Private Helper Functions
// =============================================================================

/// Determine if a directory entry should be skipped.
///
/// We skip:
/// - Hidden files/directories (starting with '.')
/// - Known system directories (.obsidian, .git, etc.)
///
/// # Arguments
/// * `entry` - The walkdir entry to check
///
/// # Returns
/// * `bool` - true if the entry should be skipped
fn should_skip_entry(entry: &walkdir::DirEntry) -> bool {
    // Get the file name as a string
    let file_name = entry.file_name().to_string_lossy();

    // Skip hidden files and directories (starting with '.')
    if file_name.starts_with('.') {
        return true;
    }

    // Skip known system directories
    if entry.file_type().is_dir() && SKIP_DIRECTORIES.contains(&file_name.as_ref()) {
        return true;
    }

    false
}

/// Check if a path points to a markdown file.
///
/// # Arguments
/// * `path` - The file path to check
///
/// # Returns
/// * `bool` - true if the file has a .md extension
fn is_markdown_file(path: &Path) -> bool {
    path.extension()
        .map(|ext| ext.eq_ignore_ascii_case(MARKDOWN_EXTENSION))
        .unwrap_or(false)
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_markdown_file() {
        // Should match .md files
        assert!(is_markdown_file(Path::new("test.md")));
        assert!(is_markdown_file(Path::new("path/to/file.md")));
        
        // Case insensitive
        assert!(is_markdown_file(Path::new("test.MD")));
        assert!(is_markdown_file(Path::new("test.Md")));

        // Should not match other files
        assert!(!is_markdown_file(Path::new("test.txt")));
        assert!(!is_markdown_file(Path::new("test.markdown")));
        assert!(!is_markdown_file(Path::new("test")));
    }

    #[test]
    fn test_discover_files_nonexistent() {
        let result = discover_files(Path::new("/nonexistent/path"));
        assert!(result.is_err());
    }
}

