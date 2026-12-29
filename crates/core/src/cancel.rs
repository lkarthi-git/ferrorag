//! Graceful shutdown signal configuration for [`crate::pipeline::Pipeline`].

use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

/// Controls how a pipeline listens for graceful shutdown signals.
pub enum ShutdownSignal {
    /// Listen for the OS Ctrl+C (SIGINT) signal and cancel the returned token.
    CtrlC,
    /// Use a caller-provided [`CancellationToken`].
    Custom(CancellationToken),
    /// Disable shutdown signal monitoring.
    None,
}

impl Default for ShutdownSignal {
    fn default() -> Self {
        Self::CtrlC
    }
}

impl ShutdownSignal {
    /// Converts this signal into an optional [`CancellationToken`].
    ///
    /// For [`ShutdownSignal::CtrlC`], spawns a background Tokio task waiting on
    /// `tokio::signal::ctrl_c()` and cancels the returned token when received.
    /// The listener task exits early if the token is cancelled externally.
    pub fn into_token(self) -> Option<CancellationToken> {
        self.into_parts().0
    }

    /// Converts this signal into its optional [`CancellationToken`] and an
    /// optional handle to the spawned OS-signal listener task so callers (such
    /// as [`crate::pipeline::Pipeline`]) can abort the listener on normal exit.
    pub(crate) fn into_parts(self) -> (Option<CancellationToken>, Option<JoinHandle<()>>) {
        match self {
            ShutdownSignal::CtrlC => {
                let token = CancellationToken::new();
                let listener_token = token.clone();
                let handle = tokio::spawn(async move {
                    tokio::select! {
                        _ = listener_token.cancelled() => {
                            // Token cancelled externally; stop waiting for Ctrl+C.
                        }
                        res = tokio::signal::ctrl_c() => {
                            match res {
                                Ok(()) => {
                                    tracing::info!("Received Ctrl+C signal, initiating graceful shutdown");
                                    listener_token.cancel();
                                }
                                Err(e) => {
                                    tracing::error!(error = %e, "Failed to listen for Ctrl+C signal");
                                }
                            }
                        }
                    }
                });
                (Some(token), Some(handle))
            }
            ShutdownSignal::Custom(token) => (Some(token), None),
            ShutdownSignal::None => (None, None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_is_ctrl_c() {
        assert!(matches!(ShutdownSignal::default(), ShutdownSignal::CtrlC));
    }

    #[tokio::test]
    async fn test_none_returns_no_token_or_handle() {
        let (token, handle) = ShutdownSignal::None.into_parts();
        assert!(token.is_none());
        assert!(handle.is_none());
    }

    #[tokio::test]
    async fn test_custom_returns_same_token_without_listener_task() {
        let custom = CancellationToken::new();
        let (token, handle) = ShutdownSignal::Custom(custom.clone()).into_parts();
        let token = token.expect("expected token");
        assert!(handle.is_none());

        assert!(!token.is_cancelled());
        custom.cancel();
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn test_ctrl_c_spawns_listener_and_stops_on_cancel() {
        let (token, handle) = ShutdownSignal::CtrlC.into_parts();
        let token = token.expect("expected token");
        let handle = handle.expect("expected listener task handle");

        assert!(!token.is_cancelled());
        token.cancel();
        // Listener task should exit promptly once token is cancelled.
        tokio::time::timeout(std::time::Duration::from_secs(2), handle)
            .await
            .expect("listener task timed out")
            .expect("listener task panicked");
    }
}
