# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pxr import Usd, UsdShade, Sdf
from PIL import Image
import pathlib

def pvs_from_texture(stage, mtl_path, texture):
    """Create a UsdPreviewSurface material that samples *texture*."""

    mtl = UsdShade.Material.Define(stage, mtl_path)
    shader = UsdShade.Shader.Define(stage, mtl_path.AppendPath("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 0.0, 0.0))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    preview_st = UsdShade.Shader.Define(stage, mtl_path.AppendPath("preview_st"));
    preview_st.CreateIdAttr("UsdPrimvarReader_float2");
    preview_st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st");
    preview_st.CreateOutput("result", Sdf.ValueTypeNames.Float2);

    diffuse_tx = UsdShade.Shader.Define(stage,mtl_path.AppendPath("DiffuseColorTx"))
    diffuse_tx.CreateIdAttr('UsdUVTexture')
    diffuse_tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(texture)
    diffuse_tx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    diffuse_tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(preview_st.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diffuse_tx.ConnectableAPI(), 'rgb')
    mtl.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mtl


def build_materials(texstage, textures, tempdir):
    """Pack *textures* into atlases and return a mapping of material UV windows."""
    imsize = 4096

    list.sort(textures)

    atlas = Image.new('RGB', (imsize, imsize))
    offset = [0, 0]
    rowheight = 0
    imcount = 0
    atlasname = "atlas_%d.png"%imcount
    texdir = tempdir

    matcount = 0;
    mtl_path = Sdf.Path('/textured/looks/combined%d'%matcount)
    matcount += 1
    mat = pvs_from_texture(texstage, mtl_path, './'+atlasname)
    textable = dict()
    for size, tex in textures:
        if tex in textable:
            continue
        with Image.open(tex) as im:
            # check if we can fit into this row
            if 4*size[0] >= imsize or 4*size[1] >= imsize:
                ptex = pathlib.Path(tex)
                mtl_path = Sdf.Path('/textured/looks/single%d'%matcount)
                matcount += 1
                single = pvs_from_texture(texstage, mtl_path, './'+str(ptex.name))
                textable[tex] = (single, 0, 0, 1, 1)
                im.save(texdir/ptex.name)
                continue

            if offset[1]+size[1] > imsize:
                #start a new row
                offset[0] += rowheight
                offset[1] = 0
                rowheight = 0
            if offset[0]+size[0] > imsize:
                atlas.save(texdir/atlasname)
                imcount += 1
                atlas.paste((0, 0, 0), (0, 0, imsize, imsize))
                offset = [0, 0]
                rowheight = 0
                atlasname = "atlas_%d.png"%imcount
                mtl_path = Sdf.Path('/textured/looks/combined%d'%matcount)
                matcount += 1
                mat = pvs_from_texture(texstage, mtl_path, './'+atlasname)

            rowheight = max(rowheight, size[0])
            #print(tex)
            atlas.paste(im.convert('RGB'), (offset[0], offset[1]))
            textable[tex] = (mat, offset[0]/imsize, 1-(offset[1]+size[1])/imsize, size[0]/imsize, size[1]/imsize)
            offset[1] += size[1]

    atlas.save(texdir/atlasname)
    return textable