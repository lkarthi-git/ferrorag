//! Unpooled token-level embeddings and span pooling utilities.
//!
//! Used by both standard document embedding (pooling `[0..seq_len]`) and late
//! chunking (pooling sub-chunk token spans after a single long-context forward pass).

/// Thread-safe boxed error type returned by pooling operations.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Row-major flattened matrix of token hidden states with shape `[seq_len, hidden_dim]`.
#[derive(Clone)]
pub struct TokenEmbeddings {
    /// Contiguous float buffer of length `seq_len * hidden_dim`.
    pub data: Vec<f32>,
    /// Number of tokens in the sequence.
    pub seq_len: usize,
    /// Dimensionality of each token vector.
    pub hidden_dim: usize,
}

impl TokenEmbeddings {
    /// Computes mean-pooled, L2-normalized vectors for each `[start, end)` token span.
    ///
    /// Empty spans (`end <= start`) and out-of-bounds spans (`end > seq_len`) are
    /// silently skipped.
    ///
    /// # Errors
    /// Returns an error if any pooled component is non-finite (`NaN` or infinite).
    pub fn pool_spans(&self, spans: &[(usize, usize)]) -> Result<Vec<Vec<f32>>, BoxError> {
        let mut final_vectors = Vec::with_capacity(spans.len());

        for &(start, end) in spans {
            let chunk_len = end.saturating_sub(start);
            if chunk_len == 0 || end > self.seq_len {
                continue;
            }

            let mut pooled = vec![0.0f32; self.hidden_dim];
            for token_idx in start..end {
                let row_start = token_idx * self.hidden_dim;
                let row = &self.data[row_start..row_start + self.hidden_dim];
                for (acc, &val) in pooled.iter_mut().zip(row.iter()) {
                    *acc += val;
                }
            }

            let inv_len = 1.0 / (chunk_len as f32);
            let mut sq_sum = 0.0f32;
            for val in &mut pooled {
                *val *= inv_len;
                sq_sum += *val * *val;
            }

            let norm = (sq_sum.sqrt() + 1e-12).max(1e-12);
            for val in &mut pooled {
                *val /= norm;
                if !val.is_finite() {
                    return Err(format!("Non-finite embedding in span ({start}..{end})").into());
                }
            }

            final_vectors.push(pooled);
        }

        Ok(final_vectors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_spans_mean_and_l2_normalize() {
        // seq_len = 3, hidden_dim = 2
        // token 0: [3.0, 0.0], token 1: [3.0, 8.0], token 2: [0.0, 4.0]
        let emb = TokenEmbeddings {
            data: vec![3.0, 0.0, 3.0, 8.0, 0.0, 4.0],
            seq_len: 3,
            hidden_dim: 2,
        };

        // span (0, 2) => mean [3.0, 4.0] => norm 5.0 => [0.6, 0.8]
        // span (2, 3) => mean [0.0, 4.0] => norm 4.0 => [0.0, 1.0]
        let pooled = emb.pool_spans(&[(0, 2), (2, 3)]).unwrap();
        assert_eq!(pooled.len(), 2);
        assert!((pooled[0][0] - 0.6).abs() < 1e-6);
        assert!((pooled[0][1] - 0.8).abs() < 1e-6);
        assert!((pooled[1][0] - 0.0).abs() < 1e-6);
        assert!((pooled[1][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pool_spans_skips_empty_and_out_of_bounds() {
        let emb = TokenEmbeddings {
            data: vec![1.0, 0.0, 0.0, 1.0],
            seq_len: 2,
            hidden_dim: 2,
        };

        let pooled = emb.pool_spans(&[(1, 1), (2, 1), (0, 5), (0, 1)]).unwrap();
        assert_eq!(pooled.len(), 1);
        assert!((pooled[0][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pool_spans_zero_vector_stays_finite() {
        let emb = TokenEmbeddings {
            data: vec![0.0, 0.0, 0.0, 0.0],
            seq_len: 2,
            hidden_dim: 2,
        };

        let pooled = emb.pool_spans(&[(0, 2)]).unwrap();
        assert_eq!(pooled.len(), 1);
        assert_eq!(pooled[0], vec![0.0, 0.0]);
    }

    #[test]
    fn test_pool_spans_errors_on_non_finite_values() {
        let emb = TokenEmbeddings {
            data: vec![f32::NAN, 1.0],
            seq_len: 1,
            hidden_dim: 2,
        };

        let err = emb.pool_spans(&[(0, 1)]).unwrap_err();
        assert!(err.to_string().contains("Non-finite"));
    }
}