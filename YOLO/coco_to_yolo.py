
def coco_bbox_to_yolo(bbox, img_width, img_height):
    """
    COCO bbox [x_min, y_min, width, height] -> YOLO [x_center, y_center, width, height] (normalized)
    """
    x_min, y_min, w, h = bbox
    
    x_center = (x_min + w / 2) / img_width
    y_center = (y_min + h / 2) / img_height
    width = w / img_width
    height = h / img_height
    
    return x_center, y_center, width, height

def segmentation_to_bbox(segmentation):
    """
    Calculates bbox from segmentation polygon
    segmentation: list of lists of points [[x1, y1, x2, y2, ...]]
    """
    if not segmentation:
        return None
        
    # Flatten list if needed (COCO segmentation is usually [[x1,y1,x2,y2...]])
    points = []
    for segment in segmentation:
        for i in range(0, len(segment), 2):
            if i+1 < len(segment):
                points.append((segment[i], segment[i+1]))
            
    if not points:
        return None
        
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    
    x_min = min(x_coords)
    x_max = max(x_coords)
    y_min = min(y_coords)
    y_max = max(y_coords)
    
    width = x_max - x_min
    height = y_max - y_min
    
    return [x_min, y_min, width, height]
