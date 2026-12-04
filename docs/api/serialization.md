# Serialization & Model Cards

Single-file binary export/loading (`.safetensors`, `.pt`, `.bin`), cache-first Hugging Face loading, versioned run folders, and automatic Markdown Model Card generation.

---

## Binary Serialization & Cache-First Loader

::: src.modeling.serialization.save_binary

::: src.modeling.serialization.load_binary

::: src.modeling.serialization.find_latest_binary

::: src.modeling.serialization.build_model_run_dir

::: src.modeling.serialization.resolve_weights_filename

::: src.modeling.serialization.load_pretrained_cache_first

---

## Model Card Generator

::: src.modeling.model_card.generate_model_card
