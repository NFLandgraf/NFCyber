#%% 1. IDPS
from pathlib import Path
import isx
import tifffile

'''
This code takes the raw .isxd files and does the following:
1. Preprocess (Temporal downsampling: Binning via averaging, Spatial: Binning via averaging)
2. Spatial Bandpass
3. Motion Correction
4. Df/f
5. maximum Projection of df/f
6. CNMFe
'''

import_folder = Path("/Users/lpaeger/Desktop/Miniscope Recordings/MPOA_Nana")
export_folder = Path("/Users/lpaeger/Desktop/Miniscope Recordings/MPOA_Nana/out")
tempor_folder = Path("/Users/lpaeger/Desktop/Miniscope Recordings/MPOA_Nana/temp")
export_folder.mkdir(parents=True, exist_ok=True)
tempor_folder.mkdir(parents=True, exist_ok=True)

rec_files = sorted([p for p in import_folder.iterdir() if ".isxd" in p.name])
print(f"Found {len(rec_files)} .isxd files in {import_folder}")

def get_shape(path):
    with tifffile.TiffFile(path) as tif:
        return tif.asarray().shape

def get_crop(base):
    if '32' in base:
        crop = [110, 50, 850, 700]
    elif '43' in base:
        crop = [130, 120, 750, 680]
    elif '48' in base:
        crop = [300, 50, 800, 670]
    elif '51' in base:
        crop = [250, 50, 750, 650]
    elif '56' in base:
        crop = [70, 80, 880, 720]
    elif '66' in base:
        crop = [250, 150, 850, 650]
    elif '72' in base:
        crop = [250, 200, 700, 600]
    elif '77' in base:
        crop = [350, 150, 750, 650]

    return crop


def preprocess(file_in, base, tempor_folder, export_file, export=True):

    # Preprocess
    print('PP')
    to_crop = get_crop(base)
    file_out = isx.make_output_file_path(file_in, str(tempor_folder), 'PP')
    isx.preprocess(file_in, file_out, 
                temporal_downsample_factor=2, 
                spatial_downsample_factor=2,
                crop_rect=to_crop, #[top_left_x, top_left_y, width, height] when tlwh
                crop_rect_format = "tlwh", 
                fix_defective_pixels=True, 
                trim_early_frames=False)
    
    print('PP done')
    return file_out

def spatial_bandpass(file_in, base, tempor_folder, export_file, export=True):

    # Spatial filter (bandpass)
    print('BP')
    file_out = isx.make_output_file_path(file_in, str(tempor_folder), 'BP')
    isx.spatial_filter(file_in, file_out, low_cutoff=0.005, high_cutoff=0.500)
    
    print('BP done')
    return file_out

def motion_correction(file_in, base, tempor_folder, export_motcor, export_timestamps, export=True):

    # Motion Correction
    print('MC')
    file_out = isx.make_output_file_path(file_in, str(tempor_folder), 'MC')
    isx.motion_correct(file_in, file_out, preserve_input_dimensions=True)
    print('MC done')

    if export:
        print('MC-export')
        isx.export_movie_to_tiff(file_out, str(export_motcor), write_invalid_frames=False)
        isx.export_movie_timestamps_to_csv(file_out, str(export_timestamps), time_ref='start')
        print('MC-export done')
    
    return file_out

def dff(file_in, base, tempor_folder, export_file, export=True):

    # Df/f
    print('DFF')
    file_out = isx.make_output_file_path(file_in, str(tempor_folder), 'DFF')
    isx.dff(file_in, file_out)
    print('DFF done')

    if export:
        print('DFF-export')
        isx.export_movie_to_tiff(file_out, str(export_file), write_invalid_frames=False)
        print('DFF-export done')

    return file_out

def max_projection(file_in, base, tempor_folder, export_file, export=True):

    # max projection
    print('MaxProj')
    file_out = isx.make_output_file_path(file_in, str(tempor_folder), 'maxproj')
    isx.project_movie(file_in, file_out)
    print('MaxProj done')

    if export:
        print('MaxProj-export')
        isx.export_isxd_image_to_tiff(file_out, str(export_file))
        print('MaxProj-export done')

    return file_out

def cnmfe(file_in, base, tempor_folder, export_traces, export_footprints, export=True):

    # CNMFe
    print('CNMFe')
    file_out = isx.make_output_file_path(file_in, str(tempor_folder), 'CNMFe')
    isx.run_cnmfe(file_in, file_out,
        output_dir=str(tempor_folder),
        cell_diameter=7,
        min_corr=0.7,
        min_pnr=7,
        bg_spatial_subsampling=2,
        ring_size_factor=1.4,
        gaussian_kernel_size=0,
        closing_kernel_size=0,
        merge_threshold=0.7,
        processing_mode="parallel_patches",
        num_threads=4,
        patch_size=80,
        patch_overlap=20,
        output_unit_type="df_over_noise")
    print('CNMFe done')


    if export:
        print('Export CNMFe')

        if not file_out.exists():
            print(f"CNMFe produced no cell set file for {base}. Skipping export.")
            return None
        
        cell_set = isx.CellSet.read(str(file_out))
        if cell_set.num_cells == 0:
            print(f"CNMFe found 0 cells for {base}. Skipping export.")
            return None
        
        isx.export_cell_set_to_csv_tiff([str(file_out)], str(export_traces), str(export_footprints))
        print('Export done')

    return file_out


for i, rec in enumerate(rec_files):
        
    base = rec.stem
    rec = str(rec)
    print(f"\n----- {base} -----  file {i}/{len(rec_files)}")

    # paths for exports
    export_preprocess  = export_folder / f"{base}_pp.tif" 
    export_spatband    = export_folder / f"{base}_pp_bp.tif" 
    export_motcor      = export_folder / f"{base}_pp_bp_motcor.tif" 
    export_movietime   = export_folder / f"{base}_pp_bp_motcor_time.csv" 
    export_dff         = export_folder / f"{base}_pp_bp_motcor_dff.tif"
    export_maxproj     = export_folder / f"{base}_pp_bp_motcor_dff_maxproj.tif" 
    export_traces      = export_folder / f"{base}_pp_bp_motcor_CNMFe_traces_dfon.csv" 
    export_footprints  = export_folder / f"{base}_pp_bp_motcor_CNMFe_footprints.tif"
     
    # do stuff
    file_pp         = preprocess(rec, base, tempor_folder, export_preprocess)
    file_bp         = spatial_bandpass(file_pp, base, tempor_folder, export_spatband)
    file_motcor     = motion_correction(file_bp, base, tempor_folder, export_motcor, export_movietime)
    file_dff        = dff(file_motcor, base, tempor_folder, export_dff)
    file_max        = max_projection(file_dff, base, tempor_folder, export_maxproj)
    file_cnmfe      = cnmfe(file_motcor, base, tempor_folder, export_traces, export_footprints)


#%% 2. Extract trace from footprints
import numpy as np
import re
import csv
import tifffile
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.ndimage 
import pandas as pd
from tqdm import tqdm

'''
The output from CNMFe is in df_over_noise and for the spike probability, we need df/f
In here, we extract the df/f from the motion-coorected trace according to the CNMFe cell footprints
1. Take the folder full of the motion-corrected and trimmed .tif files and iterate through the files
2. For each file, look for footprints in another folder that came from CNMFe
3. Mask each footprint and extract the fluorescence from the motion-coorected time series
4. Compute df/f from that fluorescence trace and save those from all the foorprints in a csv (1 csv for each mot-corr .tif)
'''

folder_timeseries = Path(r"E:\CA1Dopa_Miniscope\test\Neuro_6_trim")
folder_footprints = Path(r"E:\CA1Dopa_Miniscope\test\Neuro_7_CNMFe_footprints")
output_folder     = Path(r"E:\CA1Dopa_Miniscope\test\Out")
output_folder.mkdir(parents=True, exist_ok=True)


def get_cell_id(path):
    match = re.search(r"_C(\d+)(?=\.tiff?$)", path.name, flags=re.IGNORECASE)

    if match is None:
        raise ValueError(f"No cell ID found in filename: {path.name}")

    number = int(match.group(1))
    width = max(3, len(match.group(1)))

    return f"C{number:0{width}d}"

def save_dff_csv(dff_df, output_path, frame_rate=10):

    cells = list(dff_df.columns)
    time = np.arange(len(dff_df), dtype=float) / frame_rate

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        # First row: blank first cell, then C000, C001, ...
        writer.writerow([""] + [f" {cell}" for cell in cells])

        # Second row: cell statuses
        writer.writerow(["Time(s)/Cell Status"] + [" undecided"] * len(cells))

        # Remaining rows: time and ΔF/F values
        for frame, t in enumerate(time):
            values = [f" {dff_df.iloc[frame][cell]}" for cell in cells]
            writer.writerow([f"{t:.6g}"] + values)

def get_trace_from_footprint(tif_path, footprint, footprint_threshold=0, chunk_size=1000):

    # get the footprint correctly
    footprint = tifffile.imread(footprint)
    footprint = np.asarray(footprint, dtype=np.float32)
    footprint = np.squeeze(footprint)

    # create a weighted mask that appreciates the footprint values
    mask = footprint >= footprint_threshold * footprint.max()
    weights = footprint.copy()
    weights[~mask] = 0
    weights /= weights.sum()

    if footprint.ndim != 2:
        raise ValueError(f"Footprint must be 2D, but has shape {footprint.shape}")
    if not np.isfinite(footprint).all():
        footprint = np.nan_to_num(footprint)
    if footprint.max() <= 0:
        raise ValueError("Footprint does not contain positive values.")
    if not mask.any():
            raise ValueError("No footprint pixels passed the threshold.")

    # creates the trace according to the time series
    with tifffile.TiffFile(tif_path) as tif:
        n_frames = len(tif.pages)
        first_frame = tif.pages[0].asarray()

        if first_frame.shape != footprint.shape:
            raise ValueError(
                f"Movie frame shape {first_frame.shape} does not match "
                f"footprint shape {footprint.shape}")

        trace_raw = np.empty(n_frames, dtype=np.float32)

        for start in range(0, n_frames, chunk_size):

            stop = min(start + chunk_size, n_frames)
            movie_chunk = np.stack([tif.pages[i].asarray() for i in range(start, stop)]).astype(np.float32)
            trace_raw[start:stop] = np.tensordot(movie_chunk,weights, axes=([1, 2], [0, 1]))

    # calculates df/f from the weighted trace_raw
    trace_raw = trace_raw.astype(np.float32)
    baseline_perc = scipy.ndimage.percentile_filter(trace_raw, percentile=30, size=300, mode="nearest")
    trace_dff = (trace_raw - baseline_perc) / baseline_perc

    return trace_raw, trace_dff, weights


movie_files = sorted(path for path in folder_timeseries.iterdir() if path.is_file() and '.tif' in path.suffix.lower())

for movie_path in movie_files:

    movie_stem = movie_path.stem
    footprint_prefix = movie_stem
    footprint_files = [path for path in folder_footprints.iterdir() if path.is_file() and '.tif' in path.suffix.lower() and footprint_prefix.lower() in path.stem.lower()]
    footprint_files = sorted(footprint_files, key=lambda path: get_cell_id(path)[1])
    print(f"\nMovie: {movie_path.name}\nFootp: {footprint_files[0].stem}, total {len(footprint_files)}")

    traces_raw = {}
    traces_dff = {}
    for footprint_path in tqdm(footprint_files):

        # for each footprint, collect the trace
        cell_id = get_cell_id(footprint_path)
        trace_raw, trace_dff, weights = get_trace_from_footprint(movie_path, footprint_path)

        traces_raw[cell_id] = trace_raw
        traces_dff[cell_id] = trace_dff

    df_raw = pd.DataFrame(traces_raw)
    df_dff = pd.DataFrame(traces_dff)

    save_dff_csv(dff_df=df_raw, output_path=output_folder/f"{movie_stem}_TracesRaw.csv")
    save_dff_csv(dff_df=df_dff, output_path=output_folder/f"{movie_stem}_TracesDff.csv")


#%% 3. Quality Control
'''
This is the Quality Control
Uses the footprints for QC_spatial and the traces for QC_temporal
According to parameters, let the cells pass or not
needs PC with CaImAn installed
Outputs a csv with the per cell parameters and pass/nopass
'''
import os
from pathlib import Path
import pandas as pd
import numpy as np
from skimage import io
from skimage.measure import label, regionprops
import re
import tifffile
import scipy.sparse as sp
import caiman as cm
from caiman.components_evaluation import evaluate_components
from caiman.source_extraction.cnmf.deconvolution import GetSn


# directories
folder_motcor       = Path(r"D:\Nico\CaImAn\test\motcor")
folder_traces       = Path(r"D:\Nico\CaImAn\test\traces")
folder_footprints   = Path(r"D:\Nico\CaImAn\test\footprints")
folder_out          =      r"D:\Nico\CaImAn\test\out"

# Matching patterns, given movie base name BASE:
pattern_traces       = "{base}*.csv"
pattern_footprints  = "{base}*.tif*"

framerate = 10.0
round_to = 4
replace_what = 'motcor_trim_footprints_'
replace_with = ''


# QC_spat functions
def QC_spat_load_tif(tif_path):
    
    # loads a footprint tif and returns a 2D float image normalized to [0,1] via (H,W)
    tif_path = Path(tif_path)
    img = np.asarray(io.imread(str(tif_path)))

    # normalizing the pixel values to [0,1]
    img = img.astype(np.float32)
    vmin, vmax = float(np.nanmin(img)), float(np.nanmax(img))
    img = (img - vmin) / (vmax - vmin)

    return img

def QC_spat_segment_footprint(img, thr=0.25):
    
    # Converts a footprint weight map into a binary mask acc to threshold
    mask = img > float(thr)
    
    return mask

def QC_spat_largest_component(mask):
    
    # Returns (largest_component, n_components) for the binary mask (if empty, returns (None, 0))
    lab = label(mask)
    p = regionprops(lab)
    if len(p) == 0:
        return None, 0
    p_sorted = sorted(p, key=lambda p: p.area, reverse=True)

    return p_sorted[0], int(len(p))

def QC_spat_compute_shapemetrics(mask):
    
    # computes footprint shape metrics for the largest connected component.
    
    comp, n_comp = QC_spat_largest_component(mask)

    if comp is None:
        print('🔴 Warning: no components found')
        return {
            "area_px": np.nan,
            "perimeter_px": np.nan,
            "circularity": np.nan,
            "solidity": np.nan,
            "eccentricity": np.nan,
            "major_axis_length": np.nan,
            "minor_axis_length": np.nan,
            "axis_ratio": np.nan,
            "n_comps": 0,
        }

    # area and perimeter
    area = float(comp.area)
    perim = float(comp.perimeter) if comp.perimeter is not None else np.nan

    # circularity = 4πA / P²
    if np.isfinite(perim) and perim > 0:
        circularity = 4.0 * np.pi * area / (perim ** 2)
        circularity = float(np.clip(circularity, 0.0, 1.5))
    else:
        circularity = np.nan

    # ellipse-based shape metrics (already computed by regionprops)
    major = float(comp.axis_major_length) if comp.axis_major_length is not None else np.nan
    minor = float(comp.axis_minor_length) if comp.axis_minor_length is not None else np.nan
    axisratio = float(major/minor) if (np.isfinite(major) and np.isfinite(minor) and minor > 0) else np.nan

    return {
        "area_px": area,
        "perim_px": perim,
        "circul": circularity,
        "solid": float(comp.solidity) if comp.solidity is not None else np.nan,
        "eccentr": float(comp.eccentricity) if comp.eccentricity is not None else np.nan,
        "maj_axis_len": major,
        "min_axis_len": minor,
        "axis_ratio": axisratio,
        "n_comps": n_comp,
    }

def QC_spat_main(footprint_files, base):
    '''
    This gets all footprint files from a CNMFe output, it loops over each footprint and masks (what is considered a neuron)
    Then, according to this mask, it calculates shape metrics and saves everything in a df (all cells from all recordings as rows, metrics as columns)
    Use it to accept/reject cells according to their footprint
    '''

    print(f'{base} QC_spat start')
    files_n = len(footprint_files)
    print(f'found {files_n} footprints')

    rows = []
    maxproj = None

    # loop over every file and comp spatial things
    # one row per cell (index = filename stem) and columns containing metrics
    for tif_path in footprint_files:

        img = QC_spat_load_tif(tif_path)
        mask = QC_spat_segment_footprint(img)
        metrics = QC_spat_compute_shapemetrics(mask)

        row = {"cell_ID": tif_path.stem, **metrics}
        rows.append(row)

        # for creating a maxproj image from all footprints
        maxproj = mask.copy() if maxproj is None else (maxproj | mask)
    maxproj_u8 = (maxproj.astype(np.uint8) * 255)
    io.imsave(f"{folder_out}\\{base}_maxproj.jpg", maxproj_u8)

    # clean QC_spatial df
    df_QC_spat = pd.DataFrame(rows).set_index("cell_ID")
    col_order = ["file", "area_px", "circul", "solid", "eccentr", "axis_ratio", "n_comps", "maj_axis_len", "min_axis_len", "perim_px"]
    df_QC_spat = df_QC_spat[[c for c in col_order if c in df_QC_spat.columns] + [c for c in df_QC_spat.columns if c not in col_order]]
    numeric_cols = df_QC_spat.select_dtypes(include=["number"]).columns
    df_QC_spat[numeric_cols] = df_QC_spat[numeric_cols].round(round_to)
    df_QC_spat.index = df_QC_spat.index.str.replace(replace_what, replace_with, regex=False)

    print(f'{base} QC_spat done')
    return df_QC_spat

# QC_temp functions
def QC_temp_get_motcorr_movies(folder_motcor, folder_out):

    QC_temp_ensure_dir(folder_out)
    mmap_dir = QC_temp_ensure_dir(folder_out / "mmap_cache")

    # get the motcor movies
    #print('get motcor movies')
    motcor_movies = []
    motcor_movies.extend(sorted(folder_motcor.glob("*.tif")))
    motcor_movies = sorted(set(motcor_movies))
    print(f'{len(motcor_movies)} tifs found\n\n')

    return motcor_movies, mmap_dir

def QC_temp_ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)
    return p

def QC_temp_pick_single_match(folder, pattern):

    hits = sorted(folder.glob(pattern))
    if len(hits) == 0:
        print(f"No match for pattern '{pattern}' in {folder}")
        return None
    if len(hits) > 1:
        print('XXX Multiple hits')
        return hits[0]
    return hits[0]

def QC_temp_load_movie_as_mmap(movie_path, mmap_dir):
    
    mmap_dir.mkdir(parents=True, exist_ok=True)
    base = movie_path.stem

    # Look for any existing mmap for this movie
    existing = sorted(mmap_dir.glob(f"{base}*_frames_*.mmap"))

    if existing:
        mmap_path = existing[0]
    else:
        mmap_path = cm.save_memmap(
            [str(movie_path)],
            base_name=str(mmap_dir / base),
            order="F",
            border_to_0=0
        )

    # Yr.shape = (H*W, T), each column is one video frame, flattened into a vector of pixels
    Yr, dims, timepoints_motcor = cm.load_memmap(str(mmap_path))
    return str(mmap_path), Yr, dims, timepoints_motcor

def QC_temp_load_inscopix_traces_csv(traces_csv):
    """
    Inscopix traces CSV format:
      - header row: '', C000, C001, ...
      - second row: 'Time(s)/Cell Status', 'undecided', ...
      - remaining rows: time(s), trace values...
    Returns:
      C: (K, T) float32
      t: (T,) float32 time vector (seconds)
      cell_names: list like ['C000', 'C001', ...]
    """
    df = pd.read_csv(traces_csv, skiprows=[1])  # skip the "Cell Status" row

    # First column is time; sometimes it's unnamed ('' or 'Unnamed: 0')
    time_orig = df.iloc[:, 0].to_numpy(dtype=np.float32)
    cell_names = list(df.columns[1:])
    cell_names = [name.replace(' C', 'C') for name in cell_names]

    traces = df.iloc[:, 1:].to_numpy(dtype=np.float32)  # shape [timepoints T, neurons K]
    traces = traces.T  # transpose -> shape [neurons K, timepoints T]
    return traces, time_orig, cell_names

def QC_temp_load_footprints(footprints, dims_hw):
    
    
    footprint_names = []

    # Builds A (pixels, K) from a list of footprint tifs. Uses TIFF pixel values as weights.
    H, W = dims_hw
    cols = []
    for fp in footprints:

        # gets the footprint name
        m = re.search(r"(C\d+)", fp.stem)
        footprint_names.append(m.group(1))

        img = tifffile.imread(fp)
        img = np.squeeze(img)
        if img.shape != (H, W):
            raise ValueError(f"Footprint {fp.name} shape {img.shape} != {(H, W)}")
        cols.append(img.astype(np.float32).reshape(-1, order="F"))
    footprint_arrays = sp.csc_matrix(np.stack(cols, axis=1))

    return footprint_arrays, footprint_names

def QC_temp_compute_noise(C):
    
    # calculates noise estimate via GetSn
    K, T = C.shape
    noise = np.full(K, np.nan, dtype=np.float32)

    for k in range(K):
        y = C[k].astype(np.float32)
        try:
            noise[k] = float(GetSn(y))
        except Exception:
            pass

    return noise

def QC_temp_main(movie_path, footprint_files, mmap_dir, base):
    
    print(f'{base} QC_temp start')

    # Find matching traces CSV and load them
    traces_csv = QC_temp_pick_single_match(folder_traces, pattern_traces.format(base=base))
    if traces_csv == None:
        return None
    traces, time_orig, traces_cell_names = QC_temp_load_inscopix_traces_csv(traces_csv)
    K, T_traces = traces.shape  # number of neurons (K), number of timepoints (T)
    time_10Hz = np.arange(T_traces, dtype=np.float32) / 10.0
    print(f'use {traces_csv.stem}')
    
    # load mmap for the tif movie
    mmap_path, Yr, dims, T_movie = QC_temp_load_movie_as_mmap(movie_path, mmap_dir)
    if T_movie != T_traces:
        print(f"⚠ {base}: movie frames={T_movie}, trace timepoints={T_traces}")
    motcor_height, motcor_width = int(dims[0]), int(dims[1])
    print(f'found {len(footprint_files)} footprint files')
    
    # Build spatial footprint arrays
    footprint_arrays, footprints_cell_names = QC_temp_load_footprints(footprint_files, (motcor_height, motcor_width))
    if footprint_arrays.shape[1] != K:
        raise ValueError(f"{base}: #footprints={footprint_arrays.shape[1]} but #traces={K}")

    # sanity checks
    if len(traces_cell_names) != len(footprints_cell_names):
        raise ValueError(f"QC_temp: K mismatch: traces={len(traces_cell_names)} footprints={len(footprints_cell_names)}")
    if traces_cell_names != footprints_cell_names:
        raise ValueError(f"QC_temp: NOT SAME CELL NAMES")
    assert Yr.shape[1] == T_movie
    assert traces.shape[1] == T_traces
    assert footprint_arrays.shape[0] == Yr.shape[0]
    assert footprint_arrays.shape[1] == K

    # CaImAn QC
    fit_raw, fit_delta, erfc_raw, erfc_delta, r_values, sig_samples = evaluate_components(Yr, traces, footprint_arrays, traces, None, None, framerate)
    noise = QC_temp_compute_noise(traces)

    # create summary df
    cell_ids = [fp.stem for fp in footprint_files]  # footprint filenames as IDs
    cell_ids = [s.replace(replace_what, replace_with) for s in cell_ids]
    df_QC_temp = pd.DataFrame({
        "fit_raw": np.asarray(fit_raw),
        "fit_delta": np.asarray(fit_delta),
        "r_value": np.asarray(r_values),
        "noise_est": noise},
        index=cell_ids)
    df_QC_temp.index.name = "cell_ID"
    df_QC_temp = df_QC_temp.round(round_to)

    print(f'{base} QC_temp done')
    return df_QC_temp

# pass function
def QC_pass(df):
    # parameters that are accepting a cell when inside boundaries
    qc_params = {
        "area_px":    (50, None),
        "circul":     (0.4, None),
        "axis_ratio": (None, 5),
        "perim_px":   (20, None),
        "fit_delta":  (None, -6),
        "fit_raw":    (None, -40),
        "n_comps":    (1, 1)}

    pass_mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in qc_params.items():
        if lo is not None and hi is not None:
            pass_mask &= df[col].between(lo, hi)
        elif lo is not None:
            pass_mask &= df[col] >= lo
        elif hi is not None:
            pass_mask &= df[col] <= hi

    df["pass"] = pass_mask

    return df


# store all dfs in the list to collapse them all into one big df in the end
df_all_QC_spat = []
df_all_QC_temp = []
motcor_paths, mmap_dir = QC_temp_get_motcorr_movies(folder_motcor, folder_out)

for motcor in motcor_paths:

    base = motcor.stem
    print(f'\n\n-------{base}-------')

    # Find matching footprints
    footprint_files = sorted(folder_footprints.glob(pattern_footprints.format(base=base)))
    if len(footprint_files) == 0:
        print(f"XXX No footprint tifs for base '{base}' in {folder_footprints}")
        continue
    
    # do QC_spat
    df_QC_spat = QC_spat_main(footprint_files, base)
    if df_QC_spat is None or df_QC_spat.empty:
        continue
    df_all_QC_spat.append(df_QC_spat)

    # do _QC_temp
    df_QC_temp = QC_temp_main(motcor, footprint_files, mmap_dir, base)
    if df_QC_temp is None or df_QC_temp.empty:
        continue
    df_all_QC_temp.append(df_QC_temp)


df_QC_spat_final    = pd.concat(df_all_QC_spat, axis=0)
df_QC_temp_final    = pd.concat(df_all_QC_temp, axis=0)
df_QC_final         = pd.concat([df_QC_spat_final, df_QC_temp_final], axis=1)

df_QC_final_pass = QC_pass(df_QC_final)
df_QC_final_pass.to_csv(folder_out + '\\QC_FINAL.csv')


#%% 4. CASCADE
import os
os.chdir(r"C:\Users\landgrafn\Cascade-master")
import pandas as pd
import numpy as np
import ruamel.yaml as yaml
yaml = yaml.YAML(typ='rt')
from pathlib import Path
from cascade2p import cascade
from cascade2p.utils import plot_dFF_traces, plot_noise_level_distribution, plot_noise_matched_ground_truth
from scipy.stats import zscore
import matplotlib.pyplot as plt

'''
Takes traces (best case df/f) and models the underlying spike probabilities via CASCADE
CASCADE needs to be installed on PC
'''

folder_traces   = Path(r"E:\CA1Dopa_Miniscope\2026-11-23_NewRound_InvestigatingSmallSpikeprobValues\C_Neuro_7_CNMFe_Pyth_traces_raw_dff")
folder_out      = Path(r"E:\CA1Dopa_Miniscope\2026-11-23_NewRound_InvestigatingSmallSpikeprobValues\C_Neuro_9_Cascade_dff_scale3")
model_path      = Path(r"C:\Users\landgrafn\Cascade-master\Pretrained_models\Global_EXC_10Hz_smoothing100ms")

frame_rate = 10.0
dff_scaling = 3

replace_what = '_motcor_trim_traces_raw_dff'
replace_with = ''

def load_neurons_x_time(csv_path):
   
    # Skip the "Time(s)/Cell Status" row
    df = pd.read_csv(str(csv_path), skiprows=[1])

    time_col = df.columns[0]
    time = df[time_col].to_numpy(dtype=np.float32)

    cell_names = list(df.columns[1:])

    neurons = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    flipped = neurons.T# / 10.0
    #np.save(r"D:\new\Neuro_7_CNMFe\flip.npy", flipped)

    return flipped, time, cell_names

def plot(cell_idx=7, start=0, end=None):

    if end is None:
        end = time[-1]

    # Select time window
    mask = (time >= start) & (time <= end)

    fig, ax1 = plt.subplots(figsize=(14, 5))

    # ΔF/F
    ax1.plot(time[mask],traces_dff[cell_idx, mask],color="black",linewidth=1,label="ΔF/F")
    ax1.set_ylabel("ΔF/F", color="black")
    ax1.tick_params(axis="y", labelcolor="black")

    # CASCADE
    ax2 = ax1.twinx()
    ax2.plot(time[mask],spikeprob[cell_idx, mask],color="red",linewidth=1,alpha=0.8,label="CASCADE")
    ax2.set_ylabel("Expected spikes/frame", color="red")
    ax2.tick_params(axis="y", labelcolor="red")

    ax1.set_xlabel("Time (s)")
    ax1.set_title(f"Neuron: {cell_names[cell_idx].strip()}")

    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    plt.tight_layout()
    plt.show()

files = sorted([p for p in folder_traces.iterdir() if p.is_file() and ('.csv' in p.name)])
print(f'{len(files)} files found')

df_QC_noise_all = pd.DataFrame(columns=["QC_Cascade_noise"])
df_QC_noise_all.index.name = "cell_ID"

for trace_file in files:

    print(f'------- {trace_file.stem} -------')
    print(f'dff_scaling: {dff_scaling}')

    # calculate
    traces_dff, time, cell_names = load_neurons_x_time(trace_file)

    # Scale ΔF/F for CASCADE
    traces_dff_scaled = traces_dff * dff_scaling
    traces_z = zscore(traces_dff, axis=1)

    # calculate
    spikeprob = cascade.predict(model_path, traces_dff_scaled, threshold=0)

    #plot(cell_idx=10, start=0, end=100)
    total_spikes = np.nansum(spikeprob, axis=1)
    max_spikes = np.nanmax(spikeprob, axis=1)
    print("\nCASCADE diagnostics")
    print("Median total inferred spikes:", np.nanmedian(total_spikes))
    print("Maximum total inferred spikes:", np.nanmax(total_spikes))
    print("Median peak prediction:", np.nanmedian(max_spikes))
    print("Maximum peak prediction:", np.nanmax(max_spikes))
    print("Cells with > 1 inferred spike:", np.sum(total_spikes > 1))
    print("Cells with > 5 inferred spikes:", np.sum(total_spikes > 5))
    print("Cells with > 10 inferred spikes:", np.sum(total_spikes > 10))

    # check noise
    noise_levels = plot_noise_level_distribution(traces_dff_scaled, frame_rate)
    print("Noise levels:")
    print("Min:", np.nanmin(noise_levels))
    print("Median:", np.nanmedian(noise_levels))
    print("Max:", np.nanmax(noise_levels))

    # renaming all cells
    prefix = trace_file.stem.replace(replace_what, replace_with)
    cell_names_dff = [f"{prefix}_{c.replace(' C', 'C')}_dff" for c in cell_names]
    cell_names_zscore = [f"{prefix}_{c.replace(' C', 'C')}_dff_zscore" for c in cell_names]
    cell_names_spikeprob = [f"{prefix}_{c.replace(' C', 'C')}_dff_spikeprob" for c in cell_names]
    cell_names_QCnoise = [f"{prefix}_{c.replace(' C', 'C')}" for c in cell_names]

    # create dfs
    df_dff          = pd.DataFrame(traces_dff.T, columns=cell_names_dff)
    df_zscore       = pd.DataFrame(traces_z.T, columns=cell_names_zscore)
    df_spikeprob    = pd.DataFrame(spikeprob.T, columns=cell_names_spikeprob)
    df_QC_noise     = pd.DataFrame({"QC_Cascade_noise": noise_levels}, index=cell_names_QCnoise)
    df_QC_noise.index.name = "cell_ID"

    # merge and save
    df_out = pd.concat([df_spikeprob, df_dff, df_zscore], axis=1)
    df_out.to_csv(f'{folder_out}\\{prefix}_cascade_dff_scale{dff_scaling}.csv')
    print(f'orig: {np.shape(traces_dff)}')
    print(f'outt: {df_out.shape}')

    # append to global df (row-wise)
    df_QC_noise_all = pd.concat([df_QC_noise_all, df_QC_noise], axis=0)

df_QC_noise_all.to_csv(f'{folder_out}\\QC_Cascade_final.csv')


#%% 5. Merge csv files
'''
This is for merging 2 csvs: 
The Master_6_trim that we created during the trimming step (in there is sync Mastertime, Neuro_frames, Cam_frames and DLC coords)
The Neuro_9_Cascade traces csv (in there is framewise the spikeprob, dfovernoise and zscore for each cell)
'''
from pathlib import Path
import pandas as pd

folder_Master = Path(r"E:\CA1Dopa_Miniscope\2026-11-23_NewRound_InvestigatingSmallSpikeprobValues\D_Master_6_trim")
folder_Neuroo = Path(r"E:\CA1Dopa_Miniscope\2026-11-23_NewRound_InvestigatingSmallSpikeprobValues\C_Neuro_9_Cascade_dff_scale3")
out_folder = Path(r"E:\CA1Dopa_Miniscope\2026-11-23_NewRound_InvestigatingSmallSpikeprobValues\D_Master_10_merge_scale3")

def merge_csvs(files_Neuroo, file_master):
    
    base = file_master.stem
    base = base.replace('_master_trim', '')
    print(f'\n------- {base} -------')

    neuro_candidates = [b for b in files_Neuroo if base in b.name]
    
    if not neuro_candidates:
        # if there are no cells identified, just export the master file without any cell traces
        print(f"🔴🔴🔴 No match for: {file_master.name}, export master only")
        df_master = pd.read_csv(file_master)
        df_out = df_master
        df_out.to_csv(f'{out_folder}//{base}_final.csv', index=False)
        return

    elif len(neuro_candidates) > 1:
        print(f"🔴🔴🔴 Multiple matches for {file_master.name}: {[c.name for c in neuro_candidates]}")
        raise ValueError('helphelphelp')
    
    file_neuroo = neuro_candidates[0]
    df_master = pd.read_csv(file_master)
    df_neuroo = pd.read_csv(file_neuroo)

    # clean df_Neuroo
    #df_neuroo.columns = df_neuroo.columns.str.replace(f'{base}_', "", regex=False)
    df_neuroo = df_neuroo.reindex(sorted(df_neuroo.columns), axis=1)

    # Check row count
    if len(df_master) != len(df_neuroo):
        print(f"[SKIP] Row mismatch for {file_master.name} + {file_neuroo.name}: {len(df_master)} vs {len(df_neuroo)}")
        return
    
    if not df_master.index.equals(df_neuroo.index):
        print("🔴🔴🔴 different index!!!")

    # Merge by adding columns (side-by-side)
    df_out = pd.concat([df_master, df_neuroo], axis=1)

    # Optional: prevent duplicate column names by auto-renaming B duplicates
    if df_out.columns.duplicated().any():
        print('eeeh')
        # Rename duplicate columns that came from df_b by appending "_B"
        new_b_cols = []
        for c in df_neuroo.columns:
            new_b_cols.append(c if c not in df_master.columns else f"{c}_B")
        df_b_renamed = df_neuroo.copy()
        df_b_renamed.columns = new_b_cols
        df_out = pd.concat([df_master, df_b_renamed], axis=1)
    
    df_out = df_out.drop('Unnamed: 0', axis=1)
    cols = list(df_out.columns)
    cols.insert(2, cols.pop(cols.index('Cam_frames')))
    df_out = df_out[cols]

    df_out.to_csv(f'{out_folder}//{base}_final_scaleX.csv', index=False)
    print(f"Master: {df_master.shape[0]} rows, {df_master.shape[1]} cols")
    print(f"Neuroo: {df_neuroo.shape[0]} rows, {df_neuroo.shape[1]} cols")
    print(f"FINALE: {df_out.shape[0]} rows, {df_out.shape[1]} cols")

files_Master = sorted([p for p in folder_Master.iterdir() if p.is_file() and p.suffix.lower() == '.csv'.lower()])
files_Neuroo = sorted([p for p in folder_Neuroo.iterdir() if p.is_file() and p.suffix.lower() == '.csv'.lower()])
print(f"Found {len(files_Master)} files in files_Master and {len(files_Neuroo)} files in files_Neuroo")

for file_master in files_Master:
    merge_csvs(files_Neuroo, file_master)

