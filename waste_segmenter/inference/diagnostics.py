from waste_segmenter.inference.schemas import InferenceDiagnostics


def build_diagnostics(
    inference_time_ms: float,
    postprocessing_time_ms: float,
    device: str,
    instance_count: int,
) -> InferenceDiagnostics:
    """
    Construye los diagnósticos de la inferencia.
    """

    total_time_ms = inference_time_ms + postprocessing_time_ms

    return InferenceDiagnostics(
        inference_time_ms=round(inference_time_ms, 2),
        postprocessing_time_ms=round(postprocessing_time_ms, 2),
        total_time_ms=round(total_time_ms, 2),
        device=device,
        instance_count=instance_count,
    )