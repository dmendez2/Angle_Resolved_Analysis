from angular_calibrator import NA_Band_Angular_Calibration_Hub, Diffraction_Grating_Calibration_Hub, Determine_Max_Theoretical_Signal_Band
import laser_image_analyzer as lia
import angularly_resolved_analyzer as analyzer
from pathlib import Path
import pandas as pd
import numpy as np
import os

def Get_Ring_Count(ring_string):
    if ring_string == 'single_ring':
        return 1
    elif ring_string == 'double_ring':
        return 2
    elif ring_string == 'triple_ring':
        return 3
    elif ring_string == 'quadruple_ring':
        return 4
    else:
        return np.na

def Get_Calibration_ID_From_Measurement_ID(measurement_id):
    stripped_measurement_id = measurement_id.split('_')
    calibration_id = stripped_measurement_id[-1]
    return calibration_id

def Get_Power_From_String(power_string):
    delimited_power_string = power_string.split('_')
    mw_power = float(delimited_power_string[0])
    uw_power = float(delimited_power_string[1]) * 10**(-len(delimited_power_string[1]))
    
    total_power = mw_power + uw_power
    return total_power

def Get_Distance_From_String(distance_string):
    delimited_distance_string = distance_string.split('_')
    
    cm_to_mm_conversion = 10 # mm/cm
    distance_cm = float(delimited_distance_string[0]) # cm
    distance_mm = distance_cm * cm_to_mm_conversion # mm
    return distance_mm

def Get_Magnification_From_String(magnification_str):
    split_str = magnification_str.split('_')
    return split_str[0]

def Get_Beam_Expansion_From_String(beam_expansion_string):
    split_str = beam_expansion_string.split('_')
    return split_str[0]

def Get_Fluence(beam_power_mw, beam_area_um_squared, laser_repitition_rate = 80e6):
    beam_power_w = beam_power_mw * 1e-3 # Convert to Power to Watts
    beam_area_m_squared = beam_area_um_squared * 1e-12 # Convert Area to Meters^2
    fluence_J_m_squared = beam_power_w/(beam_area_m_squared*laser_repitition_rate) # Fluence in J/m^2
    fluence_uJ_cm_squared = fluence_J_m_squared * 1e2 # Fluence in uJ/cm^2 --> (J * 1e6)/(m^2 * 1e4) = J/m^2 * 1e2
    return fluence_uJ_cm_squared

def Process_Angular_Measurements(measurement_id, central_wavelengths, sample_names = ['sample_1'], calibration_laser = 'he_ne', angular_calibration_method = 'diffraction_grating', lens_focal_length = 200):
    # Get the calibration ID for the measurement
    calibration_id = Get_Calibration_ID_From_Measurement_ID(measurement_id)
    
    # Angular calibration methods which are supported
    valid_angular_calibration_methods = ['diffraction_grating', 'filled_numerical_aperture']
    
    if angular_calibration_method not in valid_angular_calibration_methods:
        print("Invalid Angular Calibration Method")
        return
    
    # Lasers which are supported
    valid_lasers = ['he_ne', 'tsunami']
    
    if calibration_laser not in valid_lasers:
        print("Invalid Laser Used")
        return

    # Dictionary to map magnification to numerical aperture 
    objective_magnification_to_NA_map = {'5x' : 0.14, '10x' : 0.28, '20x' : 0.42}
    objective_magnification_to_focal_length_map = {'5x' : 40, '10x' : 20, '20x': 10}

    # Setup the constants, such as the sensor pitch and the central wavelengths measured
    bw_sensor_pitch_um = 5.86
    color_sensor_pitch_um = 2.2
    color_sensor_pitch_mm = 2.2 * 1e-3
    
    # The input directories for the angular measurements of the PCSEL arrays
    measurement_directory = 'C:/Users/dm223/OneDrive/Documents/Qt/Angularly_Resolved_Spectroscopy/data/standard_capture/PD600_D156_Pattern_2'
    
    # The input directory for the angular calibration measurements
    angular_calibration_home_directory = f'{measurement_directory}/../angular_calibration'

    # The output directory for the data
    plots_output_directory = 'C:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/PD600_D156_Pattern_2/Plots/static_angularly_resolved'
    data_output_directory = 'C:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/PD600_D156_Pattern_2/Data/static_angularly_resolved'

    measurement_home_directory = f'{measurement_directory}/measurement_{measurement_id}'

    # Specify the target directory path
    objective_magnification_target_path = Path(measurement_home_directory)

    all_objective_magnification_strings = []
    if objective_magnification_target_path.exists() and objective_magnification_target_path.is_dir():
        all_objective_magnification_strings = [m.name for m in objective_magnification_target_path.iterdir() if m.is_dir() and 'x' in m.name]

    beam_property_data = {'magnification': [], 'expansion': [], 'principal axis 1 diameter (um)': [], 'principal axis 2 diameter (um)': [], 'area (um^2)': []}
    for objective_magnification_string in all_objective_magnification_strings:
        current_objective_magnification_directory = f'{measurement_home_directory}/{objective_magnification_string}'
        objective_magnification = Get_Magnification_From_String(objective_magnification_string)
        
        # Angular Calibration
        central_pixel, pixel_to_angle_conversion = None, None
        current_angular_calibration_directory = f'{angular_calibration_home_directory}/calibration_{calibration_id}/{objective_magnification_string}/{angular_calibration_method}_method/{calibration_laser}/'
        
        if not any(f.is_file() for f in Path(current_angular_calibration_directory).iterdir()):
            print(f"Error: No files found in {current_angular_calibration_directory}")
            continue
        
        if angular_calibration_method == 'diffraction_grating':
            real_space_grating_image_directory = f'{current_angular_calibration_directory}/real_space_grating_image/'
            real_space_grating_image_file = [f for f in Path(real_space_grating_image_directory).iterdir() if f.is_file()]
            
            if len(real_space_grating_image_file) > 1:
                print("ERROR: Multiple Real Space Grating Images")
                return
            
            central_pixel, pixel_to_angle_conversion = Diffraction_Grating_Calibration_Hub(current_angular_calibration_directory, real_space_grating_image_file[0], objective_magnification_to_NA_map[objective_magnification], 'peak_fitting', bw_sensor_pitch_um, magnification = 20, relay_magnification = 1/2, window_size = 20, intensity_threshold = 0.03, wantPlot = False)
        
        elif angular_calibration_method == 'filled_numerical_aperture':
            central_pixel, pixel_to_angle_conversion = NA_Band_Angular_Calibration_Hub(objective_magnification_to_NA_map[objective_magnification], current_angular_calibration_directory, want_plot = False, print_statistics = True)
        
        beam_expansion_target_path = Path(current_objective_magnification_directory)
        
        all_beam_expansion_strings = []
        if beam_expansion_target_path.exists() and beam_expansion_target_path.is_dir():
            all_beam_expansion_strings = [m.name for m in beam_expansion_target_path.iterdir() if m.is_dir() and 'x' in m.name]

        for beam_expansion_string in all_beam_expansion_strings:
            scaling_image_home_directory = f'{measurement_home_directory}/{objective_magnification_string}/{beam_expansion_string}/beam_reference/scaling_image'
            pump_beam_camera_scale_image_directory = f'{scaling_image_home_directory}/scale_0'
            beam_size_directory = f'{measurement_home_directory}/{objective_magnification_string}/{beam_expansion_string}/beam_reference/beam_image'
            
            # Get the paths for the reference array and the beam image
            pump_beam_camera_scaling_image_path = next(f for f in Path(pump_beam_camera_scale_image_directory).iterdir() if f.is_file())
            pump_beam_image_path = next(f for f in Path(beam_size_directory).iterdir() if f.is_file())
            
            # Convert the paths to images
            pump_beam_reference_array_image = lia.Load_Image(pump_beam_camera_scaling_image_path) 
            pump_beam_image = lia.Load_Image(pump_beam_image_path)
            
            pump_reference_width_px, pump_reference_height_px = lia.Determine_Dimensions_Of_Reference_Array(pump_beam_reference_array_image, adaptive_filter_size = 101, gaussian_smoothing_size = 3)
            pump_pixel_to_length, pump_beam_magnification = lia.Get_Pixel_To_Length_Conversion(pump_reference_width_px, pump_reference_height_px, bw_sensor_pitch_um, array_side_length = 200)
            principal_diameters_of_current_magnification, beam_area_of_current_magnification = lia.Get_Beam_Profile(pump_beam_image, pump_pixel_to_length)
            
            beam_property_data['magnification'].append(objective_magnification)
            beam_property_data['expansion'].append(Get_Beam_Expansion_From_String(beam_expansion_string))
            beam_property_data['principal axis 1 diameter (um)'].append(principal_diameters_of_current_magnification[0])
            beam_property_data['principal axis 2 diameter (um)'].append(principal_diameters_of_current_magnification[1])
            beam_property_data['area (um^2)'].append(beam_area_of_current_magnification)
            
            angularly_resolved_results = {}
            fourier_image_data = {}
            real_image_data = {}
            spectra_data = {}
            sample_to_power_map = {}
            for sample in sample_names:
                angularly_resolved_results[sample] = {'powers (mW)': [], 'negative_angles (degrees)': [], 'positive_angles (degrees)': [], 'fluence (uJ/cm^2)': [], 'ring_count': []}
                fourier_image_data[sample] = {'powers (mW)': [], 'distances_from_focal_plane (mm)': [], 'angles (degrees)': [], 'angular_deviations (degrees)': [], 'far_field_diameters (mm)': [], 'far_field_diameter_deviations (mm)': [], 'fluence (uJ/cm^2)': [], 'ring_count': []}
                real_image_data[sample] = {'powers (mW)': [], 'near_field_diameters (um)': [], 'near_field_diameter_deviations (um)': [], 'fluence (uJ/cm^2)': [], 'ring_id_within_cluster': [], 'parent_cluster_ring_count': []}
                
                spectra_data[sample] = {}
                sample_to_power_map[sample] = []
                
                # Directory of Lasing Images
                current_sample_image_directory = f'{measurement_home_directory}/{objective_magnification_string}/{beam_expansion_string}/images/{sample}'
                image_target_path = Path(current_sample_image_directory)
                
                # Make the parent directory for where we will save the results
                current_results_directory = f'{data_output_directory}/measurement_{measurement_id}/{objective_magnification_string}/{beam_expansion_string}/{sample}/results'
                os.makedirs(current_results_directory, exist_ok = True)
                
                if not image_target_path.exists():
                    continue
        
                # Directory of Spectra Measurements
                current_sample_spectra_directory = f'{measurement_home_directory}/{objective_magnification_string}/{beam_expansion_string}/spectra/{sample}'
                spectra_target_path = Path(current_sample_spectra_directory)
                
                if not spectra_target_path.exists():
                    continue

                # Filter and list all the power levels used during the measurement
                power_levels = [p.name for p in spectra_target_path.iterdir() if p.is_dir() and 'mw' in p.name]
                print(power_levels)
            
                for power_string in power_levels: 
                    ### Input Directories ###
                    
                    # Set up the directory path for the images of the lasing rings for the current power
                    current_power_image_directory = f'{current_sample_image_directory}/{power_string}'
                    
                    # Set up the directory path for the measurement of the spectra for the current power
                    current_power_spectra_directory = f'{current_sample_spectra_directory}/{power_string}'
                    
                    ### Fluence Calculation ###
                    power = Get_Power_From_String(power_string)
                    fluence = Get_Fluence(power, beam_area_of_current_magnification)
                    
                    ring_numbers = [d.name for d in Path(current_power_spectra_directory).iterdir() if d.is_dir() and 'ring' in d.name]
                    for r in ring_numbers:
                        # Convert the ring number string to an integer
                        ring_count = Get_Ring_Count(r)
                        
                        ### Input Directories ###
                    
                        # Set up the directory path for the images of the lasing rings for the current power
                        current_ring_image_directory = f'{current_power_image_directory}/{r}'
                    
                        # Set up the directory path for the measurement of the spectra for the current power
                        current_ring_spectra_directory = f'{current_power_spectra_directory}/{r}'
                        
                        has_files = any(item.is_file() for item in Path(current_ring_spectra_directory).iterdir())
                        if not has_files:
                            continue
                        
                        ### Output Directories ###
                    
                        # Make the parent directory for where we will save the processed plots
                        current_plotting_directory = f'{plots_output_directory}/measurement_{measurement_id}/{objective_magnification_string}/{beam_expansion_string}/{sample}/{power_string}/{r}'
                        os.makedirs(current_plotting_directory, exist_ok = True)
                    
                        # Make the parent directory for where we will save the data
                        current_data_directory = f'{data_output_directory}/measurement_{measurement_id}/{objective_magnification_string}/{beam_expansion_string}/{sample}/data/{power_string}/{r}'
                        os.makedirs(current_data_directory, exist_ok = True)
                    
                        ### Analysis of Images ###
                        camera_distances_from_lens = [d.name for d in Path(current_ring_image_directory).iterdir() if d.is_dir() and 'cm' in d.name]
                        for cd in camera_distances_from_lens:
                            current_distance_from_lens = Get_Distance_From_String(cd)
                            current_image_distance_directory = f'{current_ring_image_directory}/{cd}'
                            if current_distance_from_lens == lens_focal_length:
                                scale_images = [d.name for d in Path(current_image_distance_directory).iterdir() if d.is_dir() and 'scale' in d.name]
                                
                                for s in scale_images:
                                    current_image_scale_directory  = f'{current_image_distance_directory}/{s}'
                                    near_field_image_path = next(f for f in Path(current_image_scale_directory).iterdir() if f.is_file())
                                    
                                    # Get the paths for the lasing emission reference array
                                    lasing_emission_camera_scale_image_directory = f'{scaling_image_home_directory}/{s}'
                                    lasing_emission_camera_scaling_image_path = next(f for f in Path(lasing_emission_camera_scale_image_directory).iterdir() if f.is_file())
                
                                    # Convert the paths to images
                                    lasing_emission_reference_array_image = lia.Load_Image(lasing_emission_camera_scaling_image_path)
                                    
                                    current_sensor_pitch = None
                                    if s == 'scale_0':
                                        current_sensor_pitch = bw_sensor_pitch_um
                                    else:
                                        current_sensor_pitch = color_sensor_pitch_um
                                    
                                    lasing_reference_width_px, lasing_reference_height_px = lia.Determine_Dimensions_Of_Reference_Array(lasing_emission_reference_array_image, adaptive_filter_size = 101, gaussian_smoothing_size = 3)
                                    lasing_pixel_to_length_um, lasing_beam_magnification = lia.Get_Pixel_To_Length_Conversion(lasing_reference_width_px, lasing_reference_height_px, current_sensor_pitch, array_side_length = 200) # um/px
                                    lasing_pixel_to_length_mm = lasing_pixel_to_length_um * 1e-3 # mm/px
                                    print("Lasing Beam Magnification: ", lasing_beam_magnification)
                                    
                                    if s == 'scale_0':
                                        lasing_pixel_to_length_um = color_sensor_pitch_um/lasing_beam_magnification
                                        
                                    near_field_image = lia.Min_Max_Normalization(lia.Load_Image(near_field_image_path))
                                    filtered_image, centers = lia.Determine_Centers_From_Enclosed_Minima(near_field_image, num_rings = ring_count, lowest_intensity = 0.4, highest_intensity = 0.8, step = 0.01, min_size = 1, want_plot = False)
                                    
                                    diameters_um = []
                                    diameters_std_um = []
                                    ring_data = {'Cx': [], 'Cy': [], 'R': [], 'SIGMA': []}
                                    for c in centers:
                                        near_field_profiles = lia.Extract_Radial_Intensity_Profiles(filtered_image, c['Cx'], c['Cy'])
                                        near_field_diameter_px, near_field_diameter_std_px = lia.Get_Peak_To_Peak_Diameter(near_field_profiles, peak_prominence = 0.0001, max_distance = 15, want_smooth = False, want_plot = False, save_path = None)

                                        if not np.isnan(near_field_diameter_px):
                                            ring_data['Cx'].append(c['Cx'])
                                            ring_data['Cy'].append(c['Cy'])
                                            ring_data['R'].append(near_field_diameter_px/2)
                                            ring_data['SIGMA'].append(near_field_diameter_std_px/2)
                                        
                                        diameters_um.append(near_field_diameter_px*lasing_pixel_to_length_um)
                                        diameters_std_um.append(near_field_diameter_std_px*lasing_pixel_to_length_um)
                                        
                                    if len(ring_data['Cx']) != 0:
                                        lia.Plot_Ring_Center_And_Radius(filtered_image, ring_data, radial_conversion = lasing_pixel_to_length_um, unit = 'um', want_radial_deviation = False, save_path = f'{current_plotting_directory}/near_field_ring_fit.png')
                                    else:
                                        print("No Ring Centers Found for Power: ", power, " mw")
                                    
                                    for i in range(0, len(diameters_um)):
                                        current_ring_id = i + 1
                                        
                                        real_image_data[sample]['powers (mW)'].append(power)
                                        real_image_data[sample]['fluence (uJ/cm^2)'].append(fluence)
                                        real_image_data[sample]['near_field_diameters (um)'].append(diameters_um[i])
                                        real_image_data[sample]['near_field_diameter_deviations (um)'].append(diameters_std_um[i])
                                        real_image_data[sample]['ring_id_within_cluster'].append(current_ring_id)
                                        real_image_data[sample]['parent_cluster_ring_count'].append(ring_count)
                            else:
                                current_image_distance_directory = f'{current_ring_image_directory}/{cd}'
                                distance_from_focal_plane = (current_distance_from_lens - lens_focal_length)
                    
                                # Get the path for the far field image and load it in
                                far_field_image_path = next(f for f in Path(current_image_distance_directory).iterdir() if f.is_file())
                                far_field_image = lia.Load_Image(far_field_image_path)
                                
                                # Fit a Gaussian ring to the far field donut to get a rough estimate of the center
                                # Then we attempt to refine the center by moving the center until the diameters of the left and right peak are roughly equal
                                Cx_guess, Cy_guess, radius_guess, sigma_guess = lia.Fit_Gaussian_Ring(far_field_image, downsample = 12)
                                Cx, Cy, far_field_diameter_px, far_field_diameter_std_px = lia.Refine_Donut_Center_And_Diameter(far_field_image, Cx_guess, Cy_guess, window_size = 401, max_iters = 100, tol = 3.0)
                                
                                # Convert the diameters from pixels to mm
                                far_field_diameter_mm = far_field_diameter_px * color_sensor_pitch_mm # mm
                                far_field_diameter_std_mm = far_field_diameter_std_px * color_sensor_pitch_mm # mm
                                
                                # With the center and diameter, we can compute the angle, theta, and plot a ring onto the far field image
                                angle = lia.Get_Theta(f_obj = objective_magnification_to_focal_length_map[objective_magnification], f_lens = lens_focal_length, diameter = far_field_diameter_mm, distance_from_image_plane =  distance_from_focal_plane)
                                angular_deviation = lia.Get_Theta(f_obj = objective_magnification_to_focal_length_map[objective_magnification], f_lens = lens_focal_length, diameter = far_field_diameter_std_mm, distance_from_image_plane =  distance_from_focal_plane)
                                
                                if not np.isnan(far_field_diameter_px):
                                    ring_data = {'Cx': [Cx], 'Cy': [Cy], 'R': [far_field_diameter_px/2], 'SIGMA': [far_field_diameter_std_px/2]}
                                    lia.Plot_Ring_Center_And_Radius(far_field_image, ring_data, radial_conversion = lasing_pixel_to_length_mm, unit = 'mm', want_radial_deviation = False, save_path = f'{current_plotting_directory}/{distance_from_focal_plane}_cm_initial_ring_fit.png')
                                else:
                                    print("No Ring Centers Found for Power: ", power, " mw")
                            
                                fourier_image_data[sample]['powers (mW)'].append(power)
                                fourier_image_data[sample]['angles (degrees)'].append(angle)
                                fourier_image_data[sample]['distances_from_focal_plane (mm)'].append(distance_from_focal_plane)
                                fourier_image_data[sample]['angular_deviations (degrees)'].append(angular_deviation)
                                fourier_image_data[sample]['far_field_diameters (mm)'].append(far_field_diameter_mm)
                                fourier_image_data[sample]['far_field_diameter_deviations (mm)'].append(far_field_diameter_std_mm)
                                fourier_image_data[sample]['fluence (uJ/cm^2)'].append(fluence)
                                fourier_image_data[sample]['ring_count'].append(ring_count)
                         
                        ### Analysis of Spectra ###
                        
                        # Create a pixel band which at the start includes ALL pixels from the camera
                        pixel_band = np.arange(0, 4176)

                        # Read in the raw data arrays but subset the arrays by the band of pixels which actually have signal
                        # Subsetting the arrays will reduce a lot of memory overhead
                        raw_wavelengths, RAW_INTENSITIES = analyzer.Get_Measurements(current_ring_spectra_directory, central_wavelengths, pixel_band)
                        raw_wavelengths, RAW_INTENSITIES = np.array(raw_wavelengths), np.array(RAW_INTENSITIES)
                        raw_wavelengths, RAW_INTENSITIES = np.squeeze(np.array(raw_wavelengths)), np.squeeze(np.array(RAW_INTENSITIES))   
                
                        # If we took multiple frames then only take the first frame
                        if len(RAW_INTENSITIES.shape) == 4:
                            RAW_INTENSITIES = RAW_INTENSITIES[:, 0, :, :]
                        
                        # Process the full 2D signal
                        stitched_wavelengths = []
                        PROCESSED_INTENSITY = []
                        for pixel in pixel_band:
                            stitched_wavelengths, intensities = analyzer.Process_Individual_Data(raw_wavelengths, RAW_INTENSITIES, pixel)
                            PROCESSED_INTENSITY.append(intensities)
                        PROCESSED_INTENSITY = np.vstack(PROCESSED_INTENSITY)
                        
                        # Figure out what wavelength the lasing peak is at (Px) and where the normal angle which corresponds to a trough in signal is (Py)
                        lasing_peak_Px, normal_angle_Py = analyzer.Get_Lasing_Peak_Central_Pixels(PROCESSED_INTENSITY)
                        
                        if (lasing_peak_Px == None) or (normal_angle_Py == None):
                            continue
                        
                        # Get the pixel band corresponding to the current central pixel and pixel to angle conversion
                        pixel_band, angular_band = Determine_Max_Theoretical_Signal_Band(objective_magnification_to_NA_map[objective_magnification], pixel_to_angle_conversion, normal_angle_Py, Py_Max = 4176)
                        PROCESSED_INTENSITY = PROCESSED_INTENSITY[pixel_band, :]
                        
                        # Update the pixel band to start from 0 now since the data was subset
                        current_pixel_band = np.arange(0, len(pixel_band), 1)
                        
                        # Take the mean of the 2D intensity and plot it
                        avg_intensity = np.mean(PROCESSED_INTENSITY, axis = 0)
                        analyzer.Plot_1D_Spectra(stitched_wavelengths, avg_intensity, plotEnergy = False, plotReflectance = False, wantSave = True, savePath = f'{current_plotting_directory}/angularly_averaged_spectra.png')
                
                        # Process the angular distribution to get the true zero and the angular peaks
                        angular_peaks, angular_distribution, normalized_angular_distribution, smoothed_angular_distribution = analyzer.Process_Dominant_Lasing_Mode(angular_band, PROCESSED_INTENSITY, lasing_peak_Px, smoothing_window = 121)
                
                        analyzer.Plot_1D_Angular_Distribution(angular_band, angular_peaks, normalized_angular_distribution, smoothed_angular_distribution, wantSave = True, savePath = f'{current_plotting_directory}/angularly_resolved_lasing_spectra.png')
                        analyzer.Plot_2D_Spectra(stitched_wavelengths, angular_band, PROCESSED_INTENSITY, plotEnergy = False, plotFrequency = False, plotReflectance = False, plotRaw = False, wantSave = True, savePath = f'{current_plotting_directory}/2D_spectral_and_angularly_resolved_spectra.png')

                        angularly_resolved_results[sample]['powers (mW)'].append(power)
                        angularly_resolved_results[sample]['negative_angles (degrees)'].append(angular_peaks[0])
                        angularly_resolved_results[sample]['positive_angles (degrees)'].append(angular_peaks[1])
                        angularly_resolved_results[sample]['fluence (uJ/cm^2)'].append(fluence)
                        angularly_resolved_results[sample]['ring_count'].append(ring_count)

                        sample_to_power_map[sample].append(power_string)
                        spectra_data[sample][power_string] = {"angles": angular_band, "angular_intensities": angular_distribution}
                        
                        current_spectra_data_df = pd.DataFrame(spectra_data[sample][power_string])
                        current_spectra_data_df.to_csv(f'{current_data_directory}/{objective_magnification_string}_{power_string}_processed_spectra.csv')
                        
                # Saving Results
                current_sample_angularly_resolved_results_df = pd.DataFrame(angularly_resolved_results[sample])
                current_sample_angularly_resolved_results_df.to_csv(f'{current_results_directory}/{objective_magnification_string}_{sample}_angularly_resolved_results.csv')
                
                current_sample_fourier_image_data_df = pd.DataFrame(fourier_image_data[sample])
                current_sample_fourier_image_data_df.to_csv(f'{current_results_directory}/{objective_magnification_string}_{sample}_far_field_angular_results.csv')
                
                current_sample_real_image_data_df = pd.DataFrame(real_image_data[sample])
                current_sample_real_image_data_df.to_csv(f'{current_results_directory}/{objective_magnification_string}_{sample}_near_field_angular_results.csv')
                
                # Saving Spectral-Angularly Resolved Data
                current_multi_power_plotting_directory = f'{plots_output_directory}/measurement_{measurement_id}/{objective_magnification_string}/{beam_expansion_string}/{sample}/multi'
                os.makedirs(current_multi_power_plotting_directory, exist_ok = True)

                powers = []
                angular_data = []
                angular_distribution_data = []
                for p in sample_to_power_map[sample]:
                    powers.append(p)
                    angular_data.append(spectra_data[sample][p]['angles'])
                    angular_distribution_data.append(spectra_data[sample][p]['angular_intensities'])
                analyzer.Plot_Multi_1D_Angular_Distribution(angular_data, powers, angular_distribution_data, wantSave = True, savePath = f'{current_multi_power_plotting_directory}/{sample}_multi_power_plot')
            
                current_multi_sample_plotting_directory = f'{plots_output_directory}/measurement_{measurement_id}/{objective_magnification_string}/{beam_expansion_string}/multi'
                os.makedirs(current_multi_sample_plotting_directory, exist_ok = True)
            
            for p in sample_to_power_map[sample_names[0]]:
                angular_data = []
                angular_distribution_data = []
                for s in sample_names:
                    if s in spectra_data:
                        if p in spectra_data[s]:
                            angular_data.append(spectra_data[s][p]['angles'])
                            angular_distribution_data.append(spectra_data[s][p]['angular_intensities'])
                analyzer.Plot_Multi_1D_Angular_Distribution(angular_data, sample_names, angular_distribution_data, wantSave = True, savePath = f'{current_multi_sample_plotting_directory}/{p}_multi_sample_plot')
           
    # Saving Beam_Property Data
    beam_property_data_directory = f'{data_output_directory}/measurement_{measurement_id}/all_magnification_beam_properties'
    os.makedirs(beam_property_data_directory, exist_ok = True)
    
    beam_property_df = pd.DataFrame(beam_property_data)
    beam_property_df.to_csv(f'{beam_property_data_directory}/beam_properties.csv')
    
    #for i in range(0, len(beam_property_data['magnification'])):
    #    magnification = beam_property_data['magnification'][i]
    #    expansion = beam_property_data['expansion'][i]
        
    #    fluence_data = {'fluence': [], 'data': {}}
        
        
   
#central_wavelengths = np.arange(775, 850, 25)
central_wavelengths = np.array([825])
Process_Angular_Measurements(measurement_id = '1_1', central_wavelengths = central_wavelengths, calibration_laser = 'he_ne', angular_calibration_method = 'filled_numerical_aperture')
Process_Angular_Measurements(measurement_id = '2_2', central_wavelengths = central_wavelengths, calibration_laser = 'tsunami', angular_calibration_method = 'filled_numerical_aperture')

five_x_data = 'c:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/PD600_D156_Pattern_2/Data/static_angularly_resolved/measurement_1/5x_magnification/1x_expansion/sample_1/results/5x_magnification_sample_1_angularly_resolved_results.csv'
twenty_x_data = 'c:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/PD600_D156_Pattern_2/Data/static_angularly_resolved/measurement_1/20x_magnification/1x_expansion/sample_1/results/20x_magnification_sample_1_angularly_resolved_results.csv'

df_5x = pd.read_csv(five_x_data)
df_20x = pd.read_csv(twenty_x_data)[0:4]

fluences = [25, 35, 50, 60]
angles_5x = []
angles_20x = []
for i in range(0, 4):
    angles_5x.append(df_5x.iloc[i]['positive_angles (degrees)'])
    angles_20x.append(df_20x.iloc[i]['positive_angles (degrees)'])
    
import matplotlib.pyplot as plt
      
plt.figure(figsize=(12, 6), dpi=120)
plt.plot(fluences, angles_5x, linewidth = 1.5, alpha = 0.6, color = '#0B3C5D', label = rf'160 u$m^2$')
plt.plot(fluences, angles_20x, linewidth = 1.5, color = "#ED7C18", label = rf'20 u$m^2$')
 
ax = plt.gca()
ax.tick_params(direction = 'in', length = 6, width = 1, top = True, right = True, labeltop = False, labelright = False)
 
plt.xlabel(rf"Fluence (uJ/c$m^2$)", fontsize = 24)
plt.ylabel("Angle (deg)", fontsize = 24)
plt.xticks(fontsize = 20)
plt.yticks(fontsize = 20)
    
plt.grid(True, linestyle = "--", alpha = 0.4)
plt.legend(fontsize = 20, loc = 'best', frameon = False)
plt.tight_layout()
savePath = 'C:/Users/dm223/OneDrive/Documents/Wagner_Docs/Processed_Data/PD600_D156_Pattern_2/Plots/static_angularly_resolved/measurement_1/5x_vs_20x.svg'
plt.savefig(savePath, format="svg", bbox_inches="tight", transparent=True)


