import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.signal import savgol_filter, find_peaks
from scipy.optimize import curve_fit, least_squares
from scipy.ndimage import gaussian_filter, binary_propagation, label, center_of_mass

# Load Image Helper Function
def Load_Image(img_path):
    return cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Median Absolute Deviation scaled to standard deviation by 1.4826
def Median_Absolute_Deviation(data, want_scaled = True):
    data = np.asarray(data, dtype=float)

    if len(data) == 0:
        return np.nan

    mad = np.median(np.abs(data - np.median(data)))
    
    if want_scaled:
        return 1.4826 * mad
    else:
        return mad

def Min_Max_Normalization(data):
    data = np.asarray(data, dtype=float)
    
    if len(data) == 0:
        return np.nan
    
    min_val = np.min(data)
    max_val = np.max(data)
    if min_val == max_val:
        return np.zeros_like(data, dtype=float)
    return (data - min_val) / (max_val - min_val)

def Plot_Ring_Center_And_Radius(ring_image, ring_data, radial_conversion = 1, unit = 'px', want_radial_deviation = True, save_path = None):
    assert len(ring_data['Cx']) == len(ring_data['Cy']) == len(ring_data['R']) == len(ring_data['SIGMA'])
    num_rings = len(ring_data['Cx'])
        
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Display image
    ax.imshow(ring_image, cmap="gray")
    
    # Distinct color for each ring
    colors = plt.cm.tab10(np.linspace(0, 1, num_rings))

    # Mean radius
    for i in range(0, len(ring_data['Cx'])):
        Cx = ring_data['Cx'][i]
        Cy = ring_data['Cy'][i]
        r = ring_data['R'][i]
        sigma = ring_data['SIGMA'][i]
        
        mean_circle = patches.Circle((Cx, Cy), r, fill = False, edgecolor = colors[i], linewidth = 2, label = f"Mean radius {i} = {r*radial_conversion:.1f} {unit}")
        ax.add_patch(mean_circle)

        if want_radial_deviation:
            # -1 sigma
            inner_circle = patches.Circle((Cx, Cy), r - sigma, fill = False, edgecolor = colors[i], linewidth = 2, linestyle = "--", label = f"−1σ = {(r - sigma)*radial_conversion:.1f} {unit}")
            ax.add_patch(inner_circle)
        
            # +1 sigma
            outer_circle = patches.Circle((Cx, Cy), r + sigma, fill = False, edgecolor = colors[i], linewidth = 2, linestyle = "--", label = f"+1σ = {(r + sigma)*radial_conversion:.1f} {unit}")
            ax.add_patch(outer_circle)

        ax.scatter(Cx, Cy, s = 150, c = 'r', marker = '+')

        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.legend()

    if save_path == None:
        plt.show()
    else:
        plt.savefig(save_path)
    plt.close()

def Determine_Centers_From_Enclosed_Minima(image, num_rings, lowest_intensity, highest_intensity, step, effective_radius_multiplier = 5, min_size = 3, want_plot = True):
    # Get the shape of the image
    h, w = image.shape[:2]
    
    # Normalize the image and then determine the rough center with the RANSAC method
    normalized_image = Min_Max_Normalization(image)
    Cx_guess, Cy_guess, radius_guess, sigma_guess = Determine_Donut_Center_RANSAC(normalized_image, threshold_percentile = 75, want_plot = False)
    
    # Create an effective radius which is the guessed radius times some multiplier
    R_eff = effective_radius_multiplier * radius_guess
    
    # Create an ROI around the rings
    y_min = max(0, int(np.floor(Cy_guess - R_eff)))
    y_max = min(h, int(np.ceil(Cy_guess + R_eff)))
    x_min = max(0, int(np.floor(Cx_guess - R_eff)))
    x_max = min(w, int(np.ceil(Cx_guess + R_eff)))
    filtered_image = Min_Max_Normalization(normalized_image[y_min:y_max, x_min:x_max])
    
    # Loop through the lowest to highest intensity and determine islands within the high signal regions
    accumulated_center_candidates_mask = np.zeros_like(filtered_image, dtype=bool)
    intensity_thresholds = np.arange(lowest_intensity, highest_intensity + step, step)
    for threshold in intensity_thresholds: 
        # Identify all pixels below the current intensity threshold
        current_intensity_mask = filtered_image <= threshold
        
        # Create a seed mask containing low-intensity pixels on the image border
        # Any pixels on the border [0, :], [-1, :], [:, 0], [:, -1] will be flipped to a 1 if it is low intensity
        border_mask = np.zeros_like(current_intensity_mask, dtype=bool)
        border_mask[0, :] = current_intensity_mask[0, :]
        border_mask[-1, :] = current_intensity_mask[-1, :]
        border_mask[:, 0] = current_intensity_mask[:, 0]
        border_mask[:, -1] = current_intensity_mask[:, -1]
        
        # Propagate from the border through connected low-intensity pixels
        background = binary_propagation(input = border_mask, mask = current_intensity_mask, structure = np.ones((3, 3)))
        
        # The low intensity regions encapsulated within a high intensity region are candidates for the centers of our rings 
        # These are the low intensity regions which are not labeled as background (Background --> Low intensity regions connected to the border)
        center_candidates_mask = current_intensity_mask & ~background
        
        # Any true values of the current center candidate mask will be appended to the accumulated mask with a bitwise OR operation
        accumulated_center_candidates_mask = accumulated_center_candidates_mask | center_candidates_mask
        
        
    if want_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(filtered_image)
        axes[1].imshow(accumulated_center_candidates_mask)
        plt.show()
    
    # Label connected components (use np.ones((3, 3)) for 8-connectivity, or omit for 4-connectivity)
    labeled_mask, num_features = label(accumulated_center_candidates_mask, structure=np.ones((3, 3)))

    if num_features > 0:
        # Count pixels in each label (index 0 is background, so slice [1:])
        component_sizes = np.bincount(labeled_mask.ravel())[1:]
    
        # Filter by minimum pixel area and sort largest to smallest
        valid_labels = np.where(component_sizes >= min_size)[0] + 1  # +1 to match label IDs
        sorted_labels = valid_labels[np.argsort(component_sizes[valid_labels - 1])[::-1]]
        
        # Create a clean mask containing only components above min_size
        cleaned_mask = np.isin(labeled_mask, sorted_labels)
        
        if want_plot:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            axes[0].imshow(filtered_image)
            axes[1].imshow(cleaned_mask)
            plt.show()
        
        # Access components in order of size (largest first) & get global (x, y) centroids
        # Note: center_of_mass returns (y, x) relative to the ROI
        roi_centroids_yx = center_of_mass(accumulated_center_candidates_mask, labels=labeled_mask, index=sorted_labels)
        
        ranked_centers = []
        for lbl, (cy_roi, cx_roi) in zip(sorted_labels, roi_centroids_yx):
            ranked_centers.append({
                "Cx": cx_roi,
                "Cy": cy_roi,
                "area": int(component_sizes[lbl - 1]),
                "label": int(lbl)
            })
            
    if len(ranked_centers) < num_rings:
        print("Provided Number of Rings Does Not Match Segmented Number of Rings")
        print("Number of Rings: ", len(ranked_centers))
        return filtered_image, ranked_centers
    else:
        return filtered_image, ranked_centers[0:num_rings]
    
def Circle_From_Three_Points(p1, p2, p3):
    """Calculate circle center and radius from three points."""

    A = 2 * np.array([
        [p2[0] - p1[0], p2[1] - p1[1]],
        [p3[0] - p1[0], p3[1] - p1[1]]
    ])

    b = np.array([
        p2[0]**2 + p2[1]**2 - p1[0]**2 - p1[1]**2,
        p3[0]**2 + p3[1]**2 - p1[0]**2 - p1[1]**2
    ])

    if abs(np.linalg.det(A)) < 1e-8:
        return None

    cx, cy = np.linalg.solve(A, b)

    radius = np.sqrt((p1[0] - cx)**2 + (p1[1] - cy)**2)

    return cx, cy, radius


def Determine_Donut_Center_RANSAC(image, threshold_percentile=85,residual_threshold=3.0,radius_range=(3, 30),max_trials=3000,min_inliers=100,want_plot=True,random_state=42):
    """
    Determine the center of an individual donut using
    RANSAC circle fitting and robust least-squares refinement.

    Parameters
    ----------
    image : ndarray
        Grayscale or RGB image.

    roi : tuple
        (x_min, y_min, x_max, y_max) surrounding one donut.

    threshold_percentile : float
        Percentile used to extract candidate ring pixels.

    residual_threshold : float
        Maximum radial distance (pixels) for a RANSAC inlier.

    radius_range : tuple
        Minimum and maximum permitted circle radii.

    Returns
    -------
    center_x, center_y, radius, fit_error
    """
    
    rng = np.random.default_rng(random_state)

    # Convert image to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    gray = gray.astype(float)

    # Determine ROI
    max_idy, max_idx = np.unravel_index(np.argmax(image), image.shape)
    roi = [max_idx - 50, max_idy - 50, max_idx + 50, max_idy + 50]

    # Extract ROI
    x_min, y_min, x_max, y_max = roi
    roi_img = gray[y_min:y_max, x_min:x_max]

    # --------------------------------------------------
    # 1. Background subtraction
    # --------------------------------------------------

    # Large Gaussian blur estimates slowly varying background
    background = gaussian_filter(roi_img, sigma=25)

    corrected = roi_img - background

    # Small smoothing suppresses pixel-level noise
    corrected = gaussian_filter(corrected, sigma=1)

    # --------------------------------------------------
    # 2. Extract candidate ring pixels
    # --------------------------------------------------

    positive = corrected[corrected > 0]

    if len(positive) == 0:
        raise ValueError("No positive signal found in ROI.")

    threshold = np.percentile(positive,threshold_percentile)

    mask = corrected > threshold

    # Convert pixel locations into (x, y) coordinates
    yy, xx = np.where(mask)

    points = np.column_stack((xx, yy)).astype(float)

    if len(points) < min_inliers:
        raise ValueError("Not enough candidate ring pixels.")

    # Limit computational cost
    if len(points) > 20000:
        indices = rng.choice(len(points), 20000, replace=False)
        points = points[indices]

    # --------------------------------------------------
    # 3. RANSAC circle fitting
    # --------------------------------------------------

    best_inliers = None
    best_score = -np.inf

    for _ in range(max_trials):

        # Randomly select three points
        indices = rng.choice(len(points), 3, replace=False)

        circle = Circle_From_Three_Points(points[indices[0]],points[indices[1]],points[indices[2]])

        if circle is None:
            continue

        cx, cy, radius = circle

        # Reject unreasonable radii
        if not radius_range[0] <= radius <= radius_range[1]:
            continue

        # Calculate radial residuals
        distances = np.sqrt((points[:, 0] - cx)**2 + (points[:, 1] - cy)**2)

        residuals = np.abs(distances - radius)

        inliers = residuals < residual_threshold

        n_inliers = np.sum(inliers)

        if n_inliers < min_inliers:
            continue

        # Prefer more inliers, breaking ties by lower error
        median_error = np.median(residuals[inliers])

        score = n_inliers - 0.1 * median_error

        if score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None:
        raise RuntimeError(
            "RANSAC failed to find a suitable circle. "
            "Try adjusting the ROI or threshold."
        )

    inlier_points = points[best_inliers]

    # --------------------------------------------------
    # 4. Robust least-squares refinement
    # --------------------------------------------------

    def residual_function(params):
        cx, cy, radius = params

        distances = np.sqrt((inlier_points[:, 0] - cx)**2 +(inlier_points[:, 1] - cy)**2)

        return distances - radius

    initial = np.array([
        np.mean(inlier_points[:, 0]),
        np.mean(inlier_points[:, 1]),
        np.median(np.sqrt((inlier_points[:, 0] - np.mean(inlier_points[:, 0]))**2 +(inlier_points[:, 1] - np.mean(inlier_points[:, 1]))**2))
    ])

    result = least_squares(residual_function,initial,loss='soft_l1',f_scale=residual_threshold)

    cx, cy, radius = result.x

    # Convert ROI coordinates to full-image coordinates
    center_x = cx + x_min
    center_y = cy + y_min

    # Calculate RMS radial residual
    final_residuals = residual_function(result.x)
    fit_error = np.sqrt(np.mean(final_residuals**2))

    # --------------------------------------------------
    # 5. Plot results
    # --------------------------------------------------

    if want_plot:

        fig, ax = plt.subplots(figsize=(9, 8))

        ax.imshow(gray, cmap='gray')

        # All candidate pixels
        ax.scatter(
            points[:, 0] + x_min,
            points[:, 1] + y_min,
            s=1,
            c='yellow',
            alpha=0.25,
            label='Candidate pixels'
        )

        # RANSAC inliers
        ax.scatter(
            inlier_points[:, 0] + x_min,
            inlier_points[:, 1] + y_min,
            s=2,
            c='cyan',
            label='RANSAC inliers'
        )

        circle = plt.Circle(
            (center_x, center_y),
            radius,
            color='red',
            fill=False,
            linewidth=1.5,
            label='Fitted circle'
        )

        ax.add_patch(circle)

        ax.scatter(
            center_x,
            center_y,
            color='red',
            marker='+',
            s=100,
            label='Fitted center'
        )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_max, y_min)

        ax.legend()
        ax.set_title(
            f"Center: ({center_x:.2f}, {center_y:.2f}) | "
            f"Radius: {radius:.2f} px"
        )

        plt.show()

    return center_x, center_y, radius, fit_error

def Gaussian_2D(xy, amplitude, xo, yo, sigma_x, sigma_y, theta, offset):
    x, y = xy
    xo = float(xo)
    yo = float(yo)    
    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    g = offset + amplitude*np.exp( - (a*((x-xo)**2) + 2*b*(x-xo)*(y-yo) + c*((y-yo)**2)))
    return g.ravel()

def Get_Pixel_To_Length_Conversion(pixel_array_width, pixel_array_height, camera_sensor_pitch, array_side_length = 200):
    pixel_side_length = (pixel_array_width + pixel_array_height)/2 # pixel
    pixel_to_length = array_side_length / pixel_side_length # um/pixel
    magnification = camera_sensor_pitch / pixel_to_length
    
    return pixel_to_length, magnification

# Computes the emission angle of the laser, all inputs must be in millimeters
def Get_Theta(f_obj, f_lens, diameter, distance_from_image_plane):
    return np.rad2deg(np.arctan( (f_lens/f_obj) * (diameter/2) * (1/distance_from_image_plane)))

# Fit a 2D Gaussian to an image of a beam, fitting an X and Y beam diameter. 
# Utilize pixel to length conversion to convert the X & Y diameters from pixels to micrometers
# Then compute the beam area with the ellipse area formula: PI * diameter_x/2 * diameter_y/2
def Get_Beam_Profile(beam_image, pixel_to_length_conversion, save_path = None):
    # Find the absolute brightest pixel to center our crop
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(beam_image)
    peak_y, peak_x = max_loc[1], max_loc[0]

    # 3. Crop a Region of Interest (ROI) around the peak
    roi_size = 100  # Adjust based on the estimated size of your spot
    y_min, y_max = max(0, peak_y - roi_size), min(beam_image.shape[0], peak_y + roi_size)
    x_min, x_max = max(0, peak_x - roi_size), min(beam_image.shape[1], peak_x + roi_size)
    roi = beam_image[y_min:y_max, x_min:x_max]

    # 4. Create a coordinate grid for the ROI
    x = np.arange(roi.shape[1])
    y = np.arange(roi.shape[0])
    x, y = np.meshgrid(x, y)

    # 5. Set initial guesses for the optimization [amplitude, xo, yo, sigma_x, sigma_y, theta, offset]
    initial_guess = (max_val - min_val, roi_size, roi_size, 10, 10, 0, min_val)

    # 6. Fit the 2D Gaussian to the data
    popt, pcov = curve_fit(Gaussian_2D, (x, y), roi.ravel(), p0=initial_guess)

    # 7. Extract standard deviations and calculate 1/e² diameter
    # Note: 1/e² radius (w) = 2 * sigma -> 1/e² diameter (D) = 4 * sigma
    amplitude_fit, xo_fit, yo_fit, sigma_x_fit, sigma_y_fit, theta_fit, offset_fit = popt

    d_1e2_x = 4 * abs(sigma_x_fit)
    d_1e2_y = 4 * abs(sigma_y_fit)
    
    gaussian_diameter_x = d_1e2_x * pixel_to_length_conversion
    gaussian_diameter_y = d_1e2_y * pixel_to_length_conversion
    area = np.pi * (gaussian_diameter_x / 2) * (gaussian_diameter_y / 2)

    print(f"Area of Beam: {area:.2f} um^2")
    
    # Generate the 2D fit image grid
    fitted_data = Gaussian_2D((x, y), *popt).reshape(roi.shape)

    if save_path is not None:
        # --- PLOTTING --- #
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot 1: Original Laser Spot + Ellipse Overlay
        im1 = ax1.imshow(roi, cmap='viridis')
        ax1.set_title('Original Laser Spot (ROI)')
        fig.colorbar(im1, ax=ax1, label='Intensity')

        # Invert the angle for image coordinate system (Y-down)
        angle_deg = -np.degrees(theta_fit)

        # Create the patch explicitly for the second axis
        beam_ellipse = patches.Ellipse((xo_fit, yo_fit), width=d_1e2_x, height=d_1e2_y, angle=angle_deg, edgecolor='cyan', facecolor='none', linewidth=2, linestyle='--', label='1/e² Boundary')
        ax2.add_patch(beam_ellipse) # Adds the ellipse to the original spot subplot
        ax2.legend(loc='upper right')
    
        # Plot 2: 2D Gaussian Fit
        im2 = ax2.imshow(fitted_data, cmap='viridis')
        ax2.set_title('2D Gaussian Fit')
        fig.colorbar(im2, ax=ax2, label='Intensity')
        ax2.axvline(x=xo_fit, color='red', linestyle='--', alpha=0.6, label='Center')
        ax2.axhline(y=yo_fit, color='red', linestyle='--', alpha=0.6)
        ax2.legend(loc='upper right')

        plt.tight_layout()
        plt.savefig(save_path)
        
    return (gaussian_diameter_x, gaussian_diameter_y), area

def Adaptive_Sobel_Filter(image, adaptive_filter_size, gaussian_smoothing_size, sobel_kernel_size = 3):
    # 1. Load in grayscale and apply mild blurring to ignore camera sensor noise
    gray_img = None
    if len(image.shape) == 2:
        gray_img = image

    elif len(image.shape) == 3:
        if image.shape[2] == 3:
            gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            gray_img = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")

    else:
        raise ValueError(f"Unexpected image dimensions: {image.shape}")
    blurred = cv2.GaussianBlur(gray_img, (gaussian_smoothing_size, gaussian_smoothing_size), 0)
    
    # 3. Apply Local Adaptive Thresholding
    # Parameters explained below
    adaptive_mask = cv2.adaptiveThreshold(
        src=blurred,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY_INV, # Inverts so the square outline becomes white
        blockSize=adaptive_filter_size,                        # MUST be an odd number (e.g., 21, 31, 51, 101)
        C=7                                  # Constant subtracted from the calculated local mean
    )

    # 2. Run Sobel on both axes (using 64-bit float to preserve negative transitions)
    sobel_x = cv2.Sobel(adaptive_mask, cv2.CV_64F, 1, 0, ksize = sobel_kernel_size)
    sobel_y = cv2.Sobel(adaptive_mask, cv2.CV_64F, 0, 1, ksize = sobel_kernel_size)

    # 3. Calculate exact gradient magnitude
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    return gray_img, sobel_normalized

def Determine_Dimensions_Of_Reference_Array(image, adaptive_filter_size, gaussian_smoothing_size, sobel_kernel_size = 3, want_plot = False, save_path = None):
    # Determine the edges in the image with an adaptive sobel filter
    original_image, sobel_image = Adaptive_Sobel_Filter(image, adaptive_filter_size, gaussian_smoothing_size, sobel_kernel_size)
    
    # 3. Find all connected shapes (contours) in the image
    contours, _ = cv2.findContours(sobel_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    width, height = None, None
    if contours:
        # 4. CRUCIAL FILTER: Select ONLY the largest contour by area
        # This completely discards the scattered tiny dust particles/specks
        largest_contour = max(contours, key=cv2.contourArea)
    
        # 5. Extract only the (x, y) coordinates belonging to this largest contour
        # Reshaping makes it a clean list of [[x1, y1], [x2, y2], ...]
        pts = largest_contour.reshape(-1, 2)
    
        # 6. Fit the tightest rotated rectangle around the clean pixel cloud
        rect = cv2.minAreaRect(pts)
    
        # 7. Extract the 4 precise corner vertices
        box_points = cv2.boxPoints(rect)
        box_points = np.int64(box_points) # Convert to integer pixel coordinates
    
        # Create an output canvas for display
        output_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR)
    
        # 8. Draw the green box wrapping only the main square sample
        cv2.drawContours(output_image, [box_points], 0, (0, 255, 0), 3)
    
        # 9. Print and label the exact corners
        for i, pt in enumerate(box_points):
            # Mark each clean computed corner with a solid red dot
            cv2.circle(output_image, (pt[0], pt[1]), 8, (0, 0, 255), -1)
        
        # Calculate dimensions securely from the box points
        width = np.linalg.norm(box_points[0] - box_points[1])
        height = np.linalg.norm(box_points[1] - box_points[2])
    else:
        print("Error: Could not locate any edges to evaluate.")

    output_image_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
    
    if want_plot:
        # Render the final interactive plot layout
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(output_image_rgb)
        ax.set_title("Array Border Recognition")
        ax.axis('on')  # Keeps pixel coordinates visible on borders
        
        plt.tight_layout()
        plt.show()
        
    if save_path is not None:
        # Render the final interactive plot layout
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(output_image_rgb)
        ax.set_title("Array Border Recognition")
        ax.axis('on')  # Keeps pixel coordinates visible on borders
        
        plt.tight_layout()
        plt.savefig(save_path)
    return width, height

def Fit_Gaussian_Ring(image, downsample=4):
    image_data = np.asarray(image, dtype = float)

    # Downsample for faster fitting
    img = image_data[::downsample, ::downsample]

    h, w = img.shape

    Y, X = np.indices(img.shape)

    # --------------------------------------------------
    # 1. Initial center estimate
    # --------------------------------------------------

    background = gaussian_filter(img, sigma=30)

    corrected = img - background

    weights = np.maximum(corrected, 0)

    if np.sum(weights) == 0:
        raise ValueError("No detectable ring signal.")

    cx0 = np.sum(X * weights) / np.sum(weights)
    cy0 = np.sum(Y * weights) / np.sum(weights)

    # --------------------------------------------------
    # 2. Initial radius estimate
    # --------------------------------------------------

    distances = np.sqrt((X - cx0)**2 + (Y - cy0)**2)

    radial_bins = np.arange(0, int(np.max(distances)) + 2)

    radial_sum, _ = np.histogram(distances, bins = radial_bins, weights = weights)

    radial_count, _ = np.histogram(distances, bins = radial_bins)

    radial_profile = radial_sum / np.maximum(radial_count, 1)

    # Ignore the central region
    radial_profile[:5] = 0

    r0 = np.argmax(radial_profile)

    # Estimate ring thickness
    sigma0 = 5.0

    # --------------------------------------------------
    # 3. Gaussian annulus model
    # --------------------------------------------------

    Xn = (X - w / 2) / w
    Yn = (Y - h / 2) / h

    def model(params):

        cx, cy, radius, sigma, amplitude, b0, bx, by = params

        r = np.sqrt((X - cx)**2 + (Y - cy)**2)

        background = b0 + bx * Xn + by * Yn

        ring = amplitude * np.exp(-0.5 * ((r - radius) / sigma)**2)

        return background + ring

    # Initial background and amplitude
    b0 = np.percentile(img, 20)
    amplitude = max(np.max(img) - b0, 1)

    initial = [cx0, cy0, r0, sigma0, amplitude, b0, 0, 0]

    lower = [0, 0, 1, 1, 0, -np.inf, -np.inf, -np.inf]

    upper = [w, h, np.hypot(w, h), max(w, h), np.inf, np.inf, np.inf, np.inf]

    def residual(params):
        return (model(params) - img).ravel()

    result = least_squares(residual, initial, bounds=(lower, upper), loss='soft_l1', f_scale=max(np.std(img) * 0.5, 1), max_nfev=500)

    cx, cy, radius, sigma = result.x[:4]

    # Convert back to original image coordinates
    cx *= downsample
    cy *= downsample
    radius *= downsample
    sigma *= downsample

    return cx, cy, radius, sigma

def Extract_Radial_Intensity_Profiles(gray_img, cx, cy, num_angles=180):
  height, width = gray_img.shape
  max_radius = int(np.hypot(max(cx, width - cx), max(cy, height - cy)))
  s = np.arange(-max_radius, max_radius + 1, 1.0)

  angles = np.linspace(0, 180, num_angles, endpoint=False)
  profiles = {}

  for a in angles:
    theta = np.deg2rad(a)
    x = cx + s * np.cos(theta)
    y = cy + s * np.sin(theta)

    valid = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    x_v, y_v, s_v = x[valid], y[valid], s[valid]

    # Fast bilinear interpolation using cv2.remap or manual indexing
    x0 = np.floor(x_v).astype(int)
    y0 = np.floor(y_v).astype(int)
    dx = x_v - x0
    dy = y_v - y0

    intensity = (
        gray_img[y0, x0] * (1 - dx) * (1 - dy)
        + gray_img[y0, x0 + 1] * dx * (1 - dy)
        + gray_img[y0 + 1, x0] * (1 - dx) * dy
        + gray_img[y0 + 1, x0 + 1] * dx * dy
    )
    profiles[a] = {"position": s_v, "intensity": intensity}

  return profiles

def Refine_Donut_Center_And_Diameter(image, cx_init, cy_init, window_size=51, max_iters=15, tol=0.05):
    # Pre-smooth the image once
    smoothed_img = cv2.GaussianBlur(image, (0, 0), 2)
    cx, cy = float(cx_init), float(cy_init)

    for iteration in range(max_iters):
        profiles = Extract_Radial_Intensity_Profiles(smoothed_img, cx, cy, num_angles=180)

        valid_thetas = []
        midpoints = []
        diameters = []

        for a, data in profiles.items():
            pos = data["position"]
            # Normalize profile
            inten = data["intensity"]
            inten = (inten - inten.min()) / (inten.max() - inten.min() + 1e-8)

            smooth_inten = savgol_filter(inten, window_length=window_size, polyorder=3)
            peaks, _ = find_peaks(smooth_inten, prominence=0.05, distance=100)

            # Keep only pairs where one peak is on the negative side and one on the positive side
            neg_peaks = peaks[pos[peaks] < 0]
            pos_peaks = peaks[pos[peaks] > 0]

            if len(neg_peaks) > 0 and len(pos_peaks) > 0:
                # Take the strongest peak on each side
                p_neg = neg_peaks[np.argmax(smooth_inten[neg_peaks])]
                p_pos = pos_peaks[np.argmax(smooth_inten[pos_peaks])]

                s1, s2 = pos[p_neg], pos[p_pos]
                midpoints.append(0.5 * (s1 + s2))
                diameters.append(s2 - s1)
                valid_thetas.append(np.deg2rad(a))

        valid_thetas = np.array(valid_thetas)
        midpoints = np.array(midpoints)
        A = np.column_stack([np.cos(valid_thetas), np.sin(valid_thetas)])

        # Robust linear fit (ignores boundary-clipped outliers)
        res = least_squares(lambda delta: A @ delta - midpoints, x0=[0.0, 0.0], loss="soft_l1")
        dx, dy = res.x

        cx += dx
        cy += dy

        step_size = np.hypot(dx, dy)
        
        if step_size < tol:
            break
    
    diameter_px = np.median(diameters) # px
    diameter_px_deviation = Median_Absolute_Deviation(diameters) # px
    
    return cx, cy, diameter_px, diameter_px_deviation

def Get_Peak_To_Peak_Diameter(radial_profiles, peak_prominence = 0.05, max_distance = 15, want_smooth = False, window_size = 401, want_plot = False, save_path = None, want_print_errors = False):
    angles = np.arange(0, 180)
    diameters = []

    for a in angles:
        position = radial_profiles[a]["position"]
        intensity = Min_Max_Normalization(radial_profiles[a]["intensity"])

        # Smooth intensity
        if want_smooth:
            intensity = savgol_filter(intensity, window_length = window_size, polyorder = 3)

        # Find peaks
        peaks, properties = find_peaks(intensity, prominence = peak_prominence)
        
        # Separate peaks into negative and positive peaks
        negative_peaks = peaks[position[peaks] < 0]
        positive_peaks = peaks[position[peaks] > 0]
        
        if len(negative_peaks) == 0 and len(positive_peaks) == 0:
            if want_print_errors:
                print("No peaks found in intensity distribution for angle: ", a)
            continue
        elif len(negative_peaks) == 0:
            if want_print_errors:
                print("No negative peak found in intensity distribution for angle: ", a)
            continue
        elif len(positive_peaks) == 0:
            if want_print_errors:
                print("No positive peak found in intensity distribution for angle: ", a)
            continue
        
        # Get the closest peaks to the center (Which are likely the peaks due to the ring boundary)
        closest_negative_peak = negative_peaks[np.argmax(position[negative_peaks])]
        closest_positive_peak = positive_peaks[np.argmin(position[positive_peaks])]
        
        if np.abs(position[closest_negative_peak]) > max_distance or np.abs(position[closest_positive_peak]) > max_distance:
            continue
        
        if a%10 == 0 and want_plot:
            if save_path is not None:
                os.makedirs(save_path, exist_ok = True)
    
            plt.figure(figsize=(10, 5))
    
            plt.plot(position,intensity,alpha=0.4,label="Raw")
            plt.plot(position, intensity, label = "Smoothed")

            #plt.plot(position[peaks],intensity[peaks],"x",markersize=10)
            plt.plot(position[closest_negative_peak],intensity[closest_negative_peak],"x",markersize=10, color = 'green')
            plt.plot(position[closest_positive_peak],intensity[closest_positive_peak],"x",markersize=10, color = 'green')

            plt.xlabel("Position (pixels)")
            plt.ylabel("Intensity")
            plt.legend()

            if save_path is not None:
                plt.savefig(f'{save_path}/{a}.png')
            else:
                plt.show()
            plt.close()        
        diameters.append(np.abs(closest_positive_peak - closest_negative_peak))
        
    diameters = np.array(diameters)
    
    # Convert the diameters from pixels to um
    diameter_px = np.median(diameters) # px
    diameter_px_deviation = Median_Absolute_Deviation(diameters) # px

    return diameter_px, diameter_px_deviation