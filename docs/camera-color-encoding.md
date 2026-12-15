# ALOHA camera color encoding

The color entry (index 0) in the ROS 1 `aloha/RGBGrayscaleImage` message is
packed 8-bit RGB and is labeled `rgb8`. The RealSense publisher converts the SDK's
BGR bytes to RGB exactly once. OpenPI's camera history, the model input and Sol's
PNG encoder all receive RGB. Legacy collection stores RGB as well.

The browser preview and rollout JPEG writer convert RGB to BGR immediately
before using OpenCV's encoders. A generic OpenCV decoder returns BGR. Convert
back to RGB if passing decoded bytes to PIL or the policy.

Upgrade the ROS publisher and its consumers together. The previous RealSense
publisher put RGB bytes in a frame labeled `bgr8`. Updated consumers reject
ambiguous color frames on the ROS 1 ALOHA topics until the updated publisher
is running. Newly written rollout manifests identify the corrected convention
as `camera_color_contract=ros-rgb8-v1`. Archived JPEGs are preserved. Check the
producer version or compare against a matching Sol PNG before recoloring old
rollouts.

A separately deployed ROS 2 camera source declares its standard Image encoding.
Its preview and video recording expect RGB after decoding.
