from typing import Protocol, runtime_checkable, Any, Optional, Dict, List


@runtime_checkable
class FaceDetectorProtocol(Protocol):
    def process(self, bgr_frame: Any) -> Optional[Dict]: ...


@runtime_checkable
class HandDetectorProtocol(Protocol):
    def process(self, bgr_frame: Any) -> List[Dict]: ...


@runtime_checkable
class PipelineProtocol(Protocol):
    def process(self, *args, **kwargs) -> Optional[Dict]: ...
