"""custom_build: one Hermes plugin (ARCHITECTURE.md section 1).

So far it holds the failure module (`failures`) and the settings (`settings`), and `register()` hands
Hermes the key formats its redactor does not cover.
"""

# Supabase API key formats (ARCHITECTURE.md section 7; rule L4).
REDACTION_PATTERNS = (r"sb_secret_[A-Za-z0-9_-]{20,}", r"sb_publishable_[A-Za-z0-9_-]{20,}")


def register(ctx) -> None:
    """Called by Hermes on each load of the plugin."""
    ctx.register_redaction_patterns(REDACTION_PATTERNS)
