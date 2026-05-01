import numpy as np
from skimage.morphology import disk
from mean_orientation import mean_com


def assign_boundary_pixels(
    grain_field,
    grain_mask,
    scalar_field1,
    scalar_field2,
    euclidean_distance_thresh=None,
    radius=10,find_kam=False):
    """
    Fill zero-valued pixels in grain_field using nearest
    labelled neighbours in scalar-field space.

    Parameters
    ----------
    grain_field : 2D ndarray
        Grain ID map (0 = unassigned).
    grain_mask : 2D ndarray (bool)
        Mask defining valid region.
    scalar_field1, scalar_field2 : 2D ndarray
        scalar fields used for similarity comparison.
    euclidean_distance_thresh : float
        Maximum allowed distance in scalar space.
    radius : int
        Fixed search radius (10 pixels in every direction).
    find_kam : bool
        If True, return  a tuple of the pixel indices kam value for the pixel with the smallest kam above kam thresh.
    Returns
    -------
    grain_field_new : ndarray
        Updated grain field.
    """
    scalar_field1 = np.where(grain_mask, scalar_field1, 0)
    scalar_field2 = np.where(grain_mask, scalar_field2, 0)
    grain_field_new = grain_field.copy()
    values_to_fill = grain_mask & (grain_field == 0)
    xs, ys = np.where(values_to_fill)
    kammin= float('inf')
    rowmax, colmax = grain_field.shape
    kamlist=[]
    # Fixed disk of radius 10 (21x21 neighborhood)
    nb = disk(radius)
    rr0, cc0 = np.where(nb)  # Relative offsets
    r_center = radius  # Center offset for disk
    

    for x, y in zip(xs, ys):
        ref1 = scalar_field1[x, y]
        ref2 = scalar_field2[x, y]

        # Shift offsets to absolute positions
        rr = rr0 - r_center + x
        cc = cc0 - r_center + y

        # Keep inside image bounds
        valid = (
            (rr >= 0) & (rr < rowmax) &
            (cc >= 0) & (cc < colmax)
        )
        rr = rr[valid]
        cc = cc[valid]

        # Only already-labelled grains (non-zero)
        mask_nb = grain_field[rr, cc] != 0
        if np.sum(mask_nb) == 0:
            continue  # No candidates, leave as 0

        rr_nb = rr[mask_nb]
        cc_nb = cc[mask_nb]

        # Get scalar values of neighbours
        v1_reference = scalar_field1[rr_nb, cc_nb]
        v2_reference = scalar_field2[rr_nb, cc_nb]
        # Euclidean distance in scalar space 

        dist1 = (v1_reference - ref1) ** 2
        dist2 = (v2_reference - ref2) ** 2
        dist = np.sqrt(dist1 + dist2)
        #if (x,y)==(190,752):
        #    print ('debug',(x,y),dist.shape,np.min(dist),dist)
        #if (x,y)==(176,543):
        #    print ('debug',(x,y),dist.shape,np.min(dist),dist,np.argmin(dist),dist[np.argmin(dist)])

        # Closest unique candidate
        best_idx = np.argmin(dist)
        best_dist = dist[best_idx]
        best_gid = grain_field_new[rr_nb[best_idx], cc_nb[best_idx]]
        #if (x,y)==(140,510):
        #    print (best_gid,best_dist)
        # Assign if within threshold or no threshold
        if euclidean_distance_thresh is None or best_dist < euclidean_distance_thresh:
        #    if (x,y)==(140,510):
        #        print ('assigned',best_gid,best_dist)
            grain_field_new[x, y] = best_gid
            continue
        kamlist.append(best_dist)
        kammin=min(kammin,best_dist)
        #print ('debug','i ran for ',(x,y),best_dist,kammin)
        # Else leave as 0 (already is)     

    if find_kam:
        return grain_field_new,kammin,kamlist
    grain_field_final=remove_disconnected_labels(grain_field_new)
    return grain_field_final


from scipy.ndimage import label as scipy_label

def remove_disconnected_labels(label_layer):
    """
    For each unique label in a 2D label map, keep only the largest
    connected component. Set all smaller disconnected regions to 0.
    
    Parameters:
        label_layer : 2D numpy array of grain labels
    
    Returns:
        cleaned : 2D numpy array with disconnected smaller regions zeroed out
    """
    cleaned = label_layer.copy()
    
    unique_labels = np.unique(label_layer)
    unique_labels = unique_labels[unique_labels != 0]  # skip background
    
    for lbl in unique_labels:
        mask = (label_layer == lbl)
        
        # find all connected components within this label's mask
        structure = np.ones((3,3))
        labeled_components, n_components = scipy_label(mask, structure=structure)
        
        if n_components <= 1:
            continue  # already a single connected region, nothing to do
        
        # find the largest component
        component_sizes = np.bincount(labeled_components.ravel())
        component_sizes[0] = 0  # ignore background (component 0)
        largest_component = np.argmax(component_sizes)
        
        # zero out everything that isn't the largest component
        small_regions = mask & (labeled_components != largest_component)
        cleaned[small_regions] = 0
        
        #print(f"  Label {lbl}: removed {n_components - 1} disconnected region(s)")
    
    return cleaned