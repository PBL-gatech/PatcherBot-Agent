from .Config import Config, NumberWithUnit, Number, Boolean ,Selector
import logging

class PatchConfig(Config):
    '''
    Control of automatic patch clamp algorithm
    '''
    # Define parameters directly without try-except
    pressure_near = NumberWithUnit(45, bounds=(0, 100), doc='Pressure during approach', unit='mbar')
    pressure_sealing = NumberWithUnit(-20, bounds=(-100, 0), doc='Pressure for sealing', unit='mbar')
    pressure_ramp_increment = NumberWithUnit(-5, bounds=(-100, 0), doc='Pressure ramp increment', unit='mbar')
    pressure_ramp_max = NumberWithUnit(-30, bounds=(-1000, 0), doc='Pressure ramp maximum', unit='mbar')
    pressure_ramp_duration = NumberWithUnit(1.15, bounds=(0, 10), doc='Pressure ramp duration', unit='s')
    pulse_pressure_break_in = NumberWithUnit(-345, bounds=(-1000, 0), doc='Pressure pulse for break-in', unit='mbar')
    pulse_pressure_duration = NumberWithUnit(1, bounds=(0, 5), doc='Duration of pressure pulse for break-in', unit='s')

    min_R = NumberWithUnit(2e6, bounds=(0, 1000e6), doc='Minimum normal resistance', unit='MΩ', magnitude=1e6)
    max_R = NumberWithUnit(25e6, bounds=(0, 1000e6), doc='Maximum normal resistance', unit='MΩ', magnitude=1e6)
    max_cell_R = NumberWithUnit(300e6, bounds=(0, 1000e6), doc='Maximum cell resistance', unit='MΩ', magnitude=1e6)
    max_access_R = NumberWithUnit(70, bounds=(0, 1000), doc='Maximum access resistance', unit='MΩ', magnitude=1)
    min_cell_C = NumberWithUnit(5e-12, bounds=(0, 1), doc='Minimum cell capacitance', unit='pF', magnitude=1e-12)
    cell_distance = NumberWithUnit(20, bounds=(0, 100), doc='Initial distance above target cell', unit='μm') # 50 for Neurons, 20 for HEK cells
    max_locate_speed = NumberWithUnit(1000, bounds=(0, 10000), doc='Maximum speed for cell locating', unit='μm/s')
    search_speed = NumberWithUnit(100, bounds=(0, 10000), doc='Microscope Search/Scan speed for Adaptive Approach and Hunt', unit='\u03bcm/s')
    search_z_radius_um = NumberWithUnit(5, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Search distance above and below the estimated cell plane in Adaptive Approach and Hunt; Hunt reacquisition uses measured travel plus hunt_search_margin')
    final_search_z_radius_um = NumberWithUnit(10, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Detector-only focus range on each side of the last cell plane when Approach finishes with the cell missing')
    final_search_xy_radius_um = NumberWithUnit(5, bounds=(3, 5), unit='\u03bcm',
        doc='Planar cell-identity radius for Approach and Hunt cell shifts, and the Approach endpoint search and confirmation')
    search_xy_radius_um = NumberWithUnit(25, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Cell matching radius during Search in Adaptive Approach and Hunt; post-Spear Hunt reacquisition retains its 7 um limit')
    scan_z_radius_um = NumberWithUnit(5, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Scan distance above and below the estimated pipette plane in Adaptive Approach and Hunt')
    scan_frame_stride = Number(2, bounds=(1, 100),
        doc='Score every Nth pipette Scan frame; first and last frames are always retained (whole number)')
    scan_confirm_defocus_um = NumberWithUnit(0.5, bounds=(0.01, 100), unit='\u03bcm',
        doc='Maximum absolute predicted defocus on each settled Adaptive pipette Scan confirmation frame')
    x1_focus_mode = Selector(default='Anchor', objects=['Anchor', 'Fixed'],
        doc='X1 focus policy for new Adaptive Approach/Hunt runs: reference-derived or fixed cutoff')
    x1_focus_score_threshold = Number(0.5, bounds=(0, 1),
        doc='Minimum X1 focus score in Fixed mode; independent of box confidence and predicted defocus')
    approach_cell_max_shift = NumberWithUnit(256, bounds=(1, 10000), doc='Maximum cell-centering shift per axis during approach', unit='px')
    approach_pipette_speed = NumberWithUnit(20, bounds=(1, 10000), doc='Pipette-centering speed during approach', unit='μm/s')
    slice_start_distance = NumberWithUnit(75, bounds=(0, 100), doc='Initial distance above target cell in slice', unit='μm') # 20 um default
    max_distance = NumberWithUnit(30, bounds=(0, 100), doc='Maximum movement during hunt', unit='μm')
    hunt_soma_tracking = Boolean(False, doc='Use the accepted Search box to track a soma during Adaptive Hunt cell Shift')
    hunt_soma_preload = Boolean(False, doc="Warm the selected soma model during controller setup for Adaptive Hunt")
    hunt_soma_max_age_ms = NumberWithUnit(33, bounds=(1, 1000), unit='ms',
                                         doc='Maximum camera evidence age at a tracked XY command')
    hunt_limit_target_radius = Boolean(True, doc='Limit detection matching to the selected target radius')
    hunt_timeout = NumberWithUnit(200, bounds=(1, 3600), unit='s',
                                 doc='Overall time allowed for Adaptive Hunt')
    hunt_target_radius = NumberWithUnit(50, bounds=(1, 1000), unit='μm',
                                       doc='Maximum detection distance from the expected target when radius limiting is enabled')
    hunt_contact_distance = NumberWithUnit(5, bounds=(0.1, 100), unit='μm',
                                          doc='Maximum image-plane tip-to-cell distance for Adaptive contact success')
    hunt_contact_plane_tolerance_um = NumberWithUnit(2, bounds=(0.1, 100), unit='\u03bcm',
        doc='Maximum pipette-to-cell Z-plane difference for Adaptive contact confirmation')
    hunt_resistance_band_percent = NumberWithUnit(8, bounds=(0, 99), unit='%',
        doc='Band around the resistance-rise threshold for a half-gap contact advance; success still requires the threshold')
    hunt_search_margin = NumberWithUnit(5, bounds=(0, 100),
                                       doc='Extra microscope Search travel after preceding Spear descent', unit='\u03bcm')
    hunt_progress_cycles = Number(4, bounds=(1, 100),
                                  doc='Complete adaptive cycles between Z progress checks (whole number)')
    hunt_min_progress_percent = NumberWithUnit(25, bounds=(0, 100), unit='%',
                                               doc='Minimum pipette-to-cell Z gap reduction per cycle window')
    max_descent_speed = Number(-10,bounds=(-50,50),doc='Maximum descent speed for Neuron Hunting')
    max_clearing_speed = Number(-100,bounds=(-200,200),doc='Maximum speed for clearing Tissue during Neuron Hunting')
    use_centroid = Boolean(True, doc='Use centroid for pipette alignment during approach')
    cell_shift_fusion = Boolean(True,
        doc='Combine detector, calibration and template evidence for every Adaptive Approach/Hunt cell SHIFT; disable for template-based centering')
    track_cell = Boolean(False, doc='Track cell position during approach')
    cell_segmenter_class = Selector(default='CellSegmenter4',
        objects=['CellSegmentor1', 'CellSegmentor2', 'CellSegmenter4'],
        doc='Segmenter class used for cell observations and Search masks')
    vision_half_life_s = NumberWithUnit(1.0, bounds=(0.001, 3600), unit='s',
        doc='Time for retained visual position evidence to lose half its weight')
    cell_mask_min_area_fraction = Number(0.01, bounds=(1e-6, 1.0),
        doc='Minimum tracked area as a fraction of the original reliable cell mask from the first successful Search')
    tracking_mode = Selector(default='fast', objects=['fast', 'cellbody', 'hybrid'], doc='Cell tracking strategy during approach')
    track_max_fast_jump_px = Number(80, bounds=(1, 10000), doc='Maximum accepted fast-tracking jump in pixels')
    track_max_missed_detections = Number(3, bounds=(1, 1000),
        doc='Consecutive distinct-frame cell detection misses before stopping Spear for reacquisition (whole number)')
    track_max_unseen_travel_um = NumberWithUnit(3, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Maximum Spear travel from the last valid cell detection while the cell remains missing')
    
    max_R_increase = NumberWithUnit(1e6, bounds=(0, 500e6), doc='Increase in resistance over time', unit='MΩ', magnitude=1e6)
    cell_R_increase = Number(0.300, bounds=(0, 1), doc='Cell detection resistance limit') # in MOhm
    
    gigaseal_R = Number(1000, bounds=(100, 20000), doc='Gigaseal resistance')  # in MOhm
    gigaseal_min_delta_R = Number(15, bounds=(0, 1000), doc='Minimum resistance increase to extend deadline') # in MOhm
    hold_switch = Number(12, bounds=(1, 1000), doc='Hold switch divisor: gigaseal_R / hold_switch')
    increase_slope_gate = Number(3000, bounds=(1, 100000), doc='Slope gate divisor to increase suction')
    constant_slope_gate = Number(10, bounds=(1, 100000), doc='Slope gate divisor to maintain suction')
    decrease_slope_gate = Number(5, bounds=(1, 100000), doc='Slope gate divisor to decrease suction')
    measurement_speed = NumberWithUnit(0.200, bounds=(0.001, 5), doc='Resistance sample interval for slope', unit='s')

    seal_min_time = NumberWithUnit(15, bounds=(0, 60), doc='Minimum time for seal', unit='s')
    seal_deadline = NumberWithUnit(150, bounds=(0, 300), doc='Maximum time for seal formation', unit='s')

    Vramp_duration = NumberWithUnit(10, bounds=(0, 60), doc='Voltage ramp duration', unit='s')
    Vramp_amplitude = NumberWithUnit(-70e-3, bounds=(-200e-3, 0), doc='Holding Potential', unit='mV', magnitude=1e-3) # changed from -70 to -20 for HEK cells

    zap = Boolean(False, doc='Zap the cell to break the seal')

    cell_type_toggle = Boolean(default=False, doc='Toggle for automatic cell type protocol selection')
    cell_type = Selector(default='Plate',objects = ['Plate', 'Slice'], doc='Cell type for protocol selection')
    mode = Selector(default='Classic', objects=['Manual', 'Classic', 'Adaptive', 'Agent', 'Training'], doc='Mode for AutoPatch algorithm')
    auto_clean_pipette = Boolean(True, doc='Automatically clean pipette after attempt')
    lamp = Selector(default= '2', objects = ['1', '2', '3','4','5','6'], doc='default fluorescence cube slot')
    auto_capture_fluo = Boolean(False, doc='Capture fluorescence image on cell selection')
    cell_duplicate_radius_um = NumberWithUnit(5, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Maximum XY distance for suppressing duplicate cells during screening and promotion')
    cell_duplicate_z_tolerance_um = NumberWithUnit(5, bounds=(0.1, 1000), unit='\u03bcm',
        doc='Maximum Z-plane difference for suppressing duplicate cells during screening and promotion')
    categories = [
        ('Cell Selection', ['cell_duplicate_radius_um', 'cell_duplicate_z_tolerance_um']),
        ('Approach', ['min_R', 'max_R', 'pressure_near', 'cell_distance', 'slice_start_distance',
                      'max_locate_speed', 'search_speed', 'search_z_radius_um', 'search_xy_radius_um',
                      'final_search_z_radius_um', 'final_search_xy_radius_um',
                      'scan_z_radius_um', 'scan_frame_stride', 'scan_confirm_defocus_um', 'approach_cell_max_shift', 'approach_pipette_speed',
                      'max_clearing_speed', 'use_centroid', 'cell_shift_fusion', 'track_cell',
                      'vision_half_life_s', 'cell_mask_min_area_fraction', 'cell_segmenter_class',
                      'tracking_mode', 'track_max_fast_jump_px', 'track_max_missed_detections',
                      'track_max_unseen_travel_um']),
        ('Hunt', ['max_distance', 'max_descent_speed', 'cell_R_increase', 'hunt_search_margin', 'hunt_timeout',
                  'hunt_progress_cycles', 'hunt_min_progress_percent', 'hunt_limit_target_radius',
                  'hunt_soma_tracking', 'hunt_soma_preload', 'hunt_soma_max_age_ms', 'hunt_target_radius', 'hunt_contact_distance', 'hunt_contact_plane_tolerance_um',
                  'hunt_resistance_band_percent']),
        ('X1 focus', ['x1_focus_mode', 'x1_focus_score_threshold']),
        ('Sealing', ['pressure_sealing', 'gigaseal_R', 'gigaseal_min_delta_R', 'hold_switch', 'increase_slope_gate', 'constant_slope_gate', 'decrease_slope_gate', 'measurement_speed', 'Vramp_amplitude', 'seal_min_time', 'seal_deadline']),
        ('Break-in', ['zap', 'pressure_ramp_increment', 'pressure_ramp_max', 'pressure_ramp_duration','pulse_pressure_break_in','pulse_pressure_duration', 'max_cell_R','max_access_R','min_cell_C']),
        ('AutoPatching', ['cell_type_toggle','cell_type', 'mode','auto_clean_pipette']),
        ('Fluorescence', ['lamp', 'auto_capture_fluo'])  
    ]

    logging.getLogger().info("PatchConfig initialized successfully.")
