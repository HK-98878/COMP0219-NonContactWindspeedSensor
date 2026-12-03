import cv2
import numpy as np
import math
import time


def detect_color_center(image, color):
    # detects object and its center and its enclosing readius
    # these are standard ranges based on the sample pic but we should tune based on our real images
    
    # converts your image from the BGR colour space to the HSV (hue, saturation, value) colour space 
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # looks through the hsv image and keeps only the pixels whose colour falls in this hsv range (equivelant for red and green)
    if color == "green":
        mask = cv2.inRange(
            hsv,
            np.array([35, 50, 50]),
            np.array([85, 255, 255])
        )

    # red is circular which is why it is two ranges
    elif color == "red":
        mask1 = cv2.inRange(
            hsv,
            np.array([0, 100, 100]),
            np.array([10, 255, 255])
        )

        mask2 = cv2.inRange(
            hsv,
            np.array([170, 100, 100]),
            np.array([179, 255, 255])
        )

        # concats the two red masks ( | is bitwise OR)
        mask = mask1 | mask2


    # contour: curve that follows the boundary of an object in an image
    # this returns all masked contours and then with max the largest one is kept
    contours, _ = cv2.findContours(
        mask, # binary image created before
        cv2.RETR_EXTERNAL, # retrieve only the outermost contours of objects - returns only outer boundary
        cv2.CHAIN_APPROX_SIMPLE # how OpenCV stores the points describing the contour (compresses straight segments by keeping their endpoints)
    )

    if not contours:
        raise RuntimeError(f"No {color} object detected")

    # keeps biggest contour
    contour = max(contours, key=cv2.contourArea)

    # func that finds the smallest circle that completely encloses the detected contour & returns (x,y) of circle center + radius
    (x, y), radius = cv2.minEnclosingCircle(contour)

    # returns center + radius
    return (int(round(x)), int(round(y))), radius


image = cv2.imread("../images/gen_test4.png")

if image is None:
    raise FileNotFoundError("Image not found")


# starting timer
start_time = time.perf_counter()

# use the above function to detect pivot point + sphere 
# here green and red but sibject to changing to whatever we want 
pivot, pivot_radius = detect_color_center(image, "red")

ball_center, ball_radius = detect_color_center(image, "green")

# !!!! GIVEN APPROPRIATE CAMERA CALIBRATION!!!!

dx = ball_center[0] - pivot[0]
dy = ball_center[1] - pivot[1]

theta_rad = math.atan2(dx, dy)
theta_deg = math.degrees(theta_rad)

# ending anf calculating time
end_time = time.perf_counter()
elapsed_time = end_time - start_time
print(f"Processing time: {elapsed_time * 1000:.3f} ms")

print(f"Pivot: {pivot}")
print(f"Ball centre: {ball_center}")
print(f"Angular displacement: {theta_deg:.2f} degrees")


# visualisation
# Draw detected ball outline
cv2.circle(
    image,
    ball_center,
    int(round(ball_radius)),
    (255, 255, 255),
    2
)

# Draw centres
cv2.circle(image, pivot, 5, (0, 0, 255), -1)
cv2.circle(image, ball_center, 5, (255, 0, 0), -1)

# Draw string direction
cv2.line(image, pivot, ball_center, (255, 255, 255), 2)

# Draw vertical reference
cv2.line(
    image,
    pivot,
    (pivot[0], ball_center[1]),
    (255, 255, 0),
    2
)

# Add angle
cv2.putText(
    image,
    f"Angle: {theta_deg:.2f} deg",
    (20, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

cv2.imshow("Detected Ball and Pivot", image)

# keep open unitl a key is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()