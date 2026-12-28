"""Per-frame FFmpeg filter for local grid smoothing. No external models or files."""


def mosaic_filter(width, height, tenbit):
    if min(width, height) < 96 or width % 2 or height % 2:
        return "null"
    fmt = "yuv420p10le" if tenbit else "yuv420p"
    gray = "gray10le" if tenbit else "gray"
    # Detect long axis-aligned borders on the luma plane. Require multiple
    # horizontal and vertical runs in the same neighborhood, with flat interiors.
    div = max(1, round(max(width,height)/960))
    mw,mh = width//div,height//div
    def runs(coords):
        return f"erosion={coords},erosion={coords},erosion={coords},erosion={coords},erosion={coords},avgblur=22"
    return (
        f"format={fmt},split=3[cs_clean][cs_soft][cs_find];"
        f"[cs_find]scale={mw}:{mh}:flags=area,format=gray,sobel=scale=0.24,"
        "lut=y='if(between(val,13,165),255,0)',split=3[cs_x][cs_y][cs_edges];"
        f"[cs_x]{runs(24)}[cs_h];[cs_y]{runs(66)}[cs_v];"
        "[cs_h][cs_v]blend=all_mode=darken,lut=y='clip((val-14)*20,0,255)'[cs_grid];"
        "[cs_edges]avgblur=16,lut=y='clip((122-val)*7,0,255)'[cs_flat];"
        "[cs_grid][cs_flat]blend=all_mode=darken,avgblur=4,split[cs_y0][cs_uv0];"
        f"[cs_y0]scale={width}:{height}:out_range=full,format={gray}[cs_luma];"
        f"[cs_uv0]scale={width//2}:{height//2}:out_range=full,format={gray}[cs_chroma];"
        f"[cs_luma][cs_chroma]mergeplanes=map1s=1:map2s=1:format={fmt},setrange=limited[cs_mask];"
        f"[cs_soft]gblur=sigma={4.5*div}:steps=2[cs_rebuilt];"
        "[cs_clean][cs_rebuilt][cs_mask]maskedmerge"
    )
