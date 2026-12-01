"""Writes one textured .glb."""
import json, struct
import cv2

def write_glb(path, V, Nn, UV, F, atlas, wrap=False, rough=.55):
    ok, png = cv2.imencode('.png', atlas); png = png.tobytes()
    parts = [V.tobytes(), Nn.tobytes(), UV.tobytes(), F.tobytes(), png]; offs = []; buf = b''
    for p in parts: offs.append(len(buf)); buf += p + b'\0' * ((4 - len(p) % 4) % 4)
    bv = [dict(buffer=0, byteOffset=o, byteLength=len(p)) for o, p in zip(offs, parts)]
    for i in range(3): bv[i]['target'] = 34962
    bv[3]['target'] = 34963
    acc = [dict(bufferView=0, componentType=5126, count=len(V), type='VEC3', min=V.min(0).tolist(), max=V.max(0).tolist()),
           dict(bufferView=1, componentType=5126, count=len(V), type='VEC3'), dict(bufferView=2, componentType=5126, count=len(V), type='VEC2'),
           dict(bufferView=3, componentType=5125, count=F.size, type='SCALAR')]
    gl = dict(asset=dict(version='2.0', generator='product-3d'), scene=0, scenes=[dict(nodes=[0])],
              nodes=[dict(mesh=0, name='product')], meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])],
              materials=[dict(name='label', pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=rough))],
              textures=[dict(source=0, sampler=0)], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497 if wrap else 33071, wrapT=33071)],   # a wrapped label repeats sideways, so its join filters cleanly
              images=[dict(bufferView=4, mimeType='image/png')], accessors=acc, bufferViews=bv, buffers=[dict(byteLength=len(buf))])
    js = json.dumps(gl).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + buf)
