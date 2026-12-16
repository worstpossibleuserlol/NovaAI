# Security policy

Do not publish credentials, private training data, model checkpoints containing personal information, or details that expose a private deployment.

For security concerns in this repository, use GitHub's private vulnerability reporting feature if enabled. Otherwise, open a minimal issue without exploit details and request a private contact channel.

The optional API server binds to localhost by default and has no built-in authentication. Do not expose it publicly without authentication, rate limiting, request-size limits and network controls.
