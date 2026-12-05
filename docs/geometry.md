# Carry the geometry, not just the label

[Implementation](../highlights/geometry.py) · [Tests](../tests/test_core.py)

A size label previously had inconsistent interpretations across the interface and worker. This module turns it into a versioned contract containing output pixels, latent dimensions, token dimensions and view scale. The worker checks that contract against its actual codec and token sizes before using it.

For a 16:9 native 4K view, the contract gives 4096 × 2304 pixels, a 144 × 256 latent grid at stride 16, and a 72 × 128 token grid at 32 pixels per token. Those are three different quantities.

1K and 2K retain the application's area-based definitions; 4K uses the native long edge. These are explicitly application conventions. Unsupported labels and mismatched grids raise errors instead of silently choosing a smaller image.

**Boundary:** the internal callers supply positive integer codec and token strides. This module is not a complete validator for hostile arbitrary inputs; request-level validation belongs at the API boundary.
