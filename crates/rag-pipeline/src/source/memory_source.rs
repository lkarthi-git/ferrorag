//! In-memory [`Source`] implementation for testing, demos, and paced streams.

use ferro_core::source::Source;
use std::collections::VecDeque;
use std::time::Duration;

/// A [`Source`] backed by an in-memory FIFO queue with an optional per-item delay.
pub struct MemorySource<T> {
    items: VecDeque<T>,
    interval: Duration,
}

impl<T> MemorySource<T> {
    /// Creates a new `MemorySource` that yields `items` in order, sleeping for
    /// `interval` before emitting each item when `interval` is non-zero.
    pub fn new(items: Vec<T>, interval: Duration) -> Self {
        Self {
            items: VecDeque::from(items),
            interval,
        }
    }
}

// Ensure T is Send if your pipeline requires items to be sent across threads
impl<T: Send + Unpin> Source for MemorySource<T> {
    type Item = T;
    type Error = std::io::Error;

    async fn next(&mut self) -> Result<Option<Self::Item>, Self::Error> {
        if self.items.is_empty() {
            return Ok(None);
        }
        
        let item = self.items.pop_front().unwrap();
        
        // Optimize: skip the await machinery entirely if interval is zero
        if !self.interval.is_zero() {
            tokio::time::sleep(self.interval).await;
        }
        
        Ok(Some(item))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_yields_items_in_fifo_order() {
        let mut source = MemorySource::new(vec![10, 20, 30], Duration::ZERO);

        assert_eq!(source.next().await.unwrap(), Some(10));
        assert_eq!(source.next().await.unwrap(), Some(20));
        assert_eq!(source.next().await.unwrap(), Some(30));
        assert_eq!(source.next().await.unwrap(), None);
    }

    #[tokio::test]
    async fn test_empty_source_returns_none() {
        let mut source = MemorySource::<String>::new(vec![], Duration::ZERO);
        assert_eq!(source.next().await.unwrap(), None);
    }

    #[tokio::test]
    async fn test_respects_emit_interval() {
        tokio::time::pause();
        let interval = Duration::from_secs(2);
        let mut source = MemorySource::new(vec!["a", "b"], interval);

        let start = tokio::time::Instant::now();
        assert_eq!(source.next().await.unwrap(), Some("a"));
        assert!(start.elapsed() >= interval);

        assert_eq!(source.next().await.unwrap(), Some("b"));
        assert!(start.elapsed() >= interval * 2);

        assert_eq!(source.next().await.unwrap(), None);
    }
}