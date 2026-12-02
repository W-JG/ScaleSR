from .nodes import ScaleSRModelLoader, ScaleSRUpscale

NODE_CLASS_MAPPINGS = {
    "ScaleSRModelLoader": ScaleSRModelLoader,
    "ScaleSRUpscale": ScaleSRUpscale,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ScaleSRModelLoader": "ScaleSR Model Loader",
    "ScaleSRUpscale": "ScaleSR Upscale",
}
