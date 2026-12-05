# 3D basketball-hoop target in the header.frame_id frame.
# header.stamp is the exposure time of the image used for the estimate.
std_msgs/Header header

# Rim inner-circle centre, metres.
geometry_msgs/Point center

# Unit normal of the rim plane, pointing toward the camera.
geometry_msgs/Vector3 normal

# Row-major 3x3 position covariance in the header frame.
float32[9] covariance

float32 confidence

uint8 status
uint8 source

string debug

uint8 STATUS_INIT=0
uint8 STATUS_TRACKING=1
uint8 STATUS_DEGRADED=2
uint8 STATUS_LOST=3
uint8 STATUS_INVALID=4
uint8 STATUS_OUT_OF_FOV=5

uint8 SOURCE_NONE=0
uint8 SOURCE_YOLO_DEPTH=1
uint8 SOURCE_YOLO_MONO=2
uint8 SOURCE_DEPTH_ONLY=3
