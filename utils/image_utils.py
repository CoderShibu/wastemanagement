def process_image_maintain_aspect(image, target_size=224):
    """Resize image maintaining aspect ratio and pad if needed"""
    w, h = image.size
    ratio = float(w) / float(h)
    
    if ratio > 1:  # width > height
        new_w = target_size
        new_h = int(target_size / ratio)
    else:  # height >= width
        new_h = target_size
        new_w = int(target_size * ratio)
    
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # Create new image with padding
    new_image = Image.new('RGB', (target_size, target_size), (0, 0, 0))
    paste_x = (target_size - new_w) // 2
    paste_y = (target_size - new_h) // 2
    new_image.paste(image, (paste_x, paste_y))
    
    return new_image