"""
HRN RunPod Serverless Handler
3D Face Reconstruction from single image
"""

import runpod
import base64
import os
import cv2
import numpy as np
import tempfile
import json
import trimesh
from io import BytesIO

# Initialize model globally for warm start
reconstructor = None

def init_model():
    """Initialize HRN model (called once on cold start)"""
    global reconstructor
    if reconstructor is None:
        from models.hrn import Reconstructor
        params = [
            '--checkpoints_dir', 'assets/pretrained_models',
            '--name', 'hrn_v1.1',
            '--epoch', '10',
        ]
        reconstructor = Reconstructor(params)
        print("HRN model initialized successfully!")
    return reconstructor


def decode_base64_image(base64_string):
    """Decode base64 string to OpenCV image"""
    # Remove header if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    img_bytes = base64.b64decode(base64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def mesh_to_obj_string(vertices, faces, normals=None):
    """Convert mesh data to OBJ format string"""
    lines = []
    
    # Write vertices
    for v in vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    
    # Write normals if available
    if normals is not None:
        for n in normals:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    
    # Write faces (1-indexed in OBJ format)
    for f in faces:
        if normals is not None:
            lines.append(f"f {f[0]+1}//{f[0]+1} {f[1]+1}//{f[1]+1} {f[2]+1}//{f[2]+1}")
        else:
            lines.append(f"f {f[0]+1} {f[1]+1} {f[2]+1}")
    
    return '\n'.join(lines)


def handler(event):
    """
    RunPod Serverless Handler
    
    Input:
        - image: base64 encoded image string
        - return_format: 'obj' (default) or 'json'
    
    Output:
        - mesh_obj: OBJ format string (if return_format='obj')
        - vertices: list of vertices (if return_format='json')
        - faces: list of faces (if return_format='json')
    """
    try:
        job_input = event.get("input", {})
        
        # Get input image
        image_base64 = job_input.get("image")
        if not image_base64:
            return {"error": "No image provided"}
        
        return_format = job_input.get("return_format", "obj")
        
        # Initialize model
        model = init_model()
        
        # Decode image
        img = decode_base64_image(image_base64)
        if img is None:
            return {"error": "Failed to decode image"}
        
        print(f"Processing image: {img.shape}")
        
        # Create temp directory for output
        with tempfile.TemporaryDirectory() as temp_dir:
            # Run HRN reconstruction
            output = model.predict(img, visualize=False, out_dir=temp_dir, save_name='result')
            
            # Get mesh data from model
            # The model saves mesh to output directory
            obj_path = os.path.join(temp_dir, 'result', 'result_mid_mesh.obj')
            
            if os.path.exists(obj_path):
                # Load mesh using trimesh
                mesh = trimesh.load(obj_path)
                vertices = mesh.vertices.tolist()
                faces = mesh.faces.tolist()
                
                if return_format == 'json':
                    return {
                        "success": True,
                        "vertices": vertices,
                        "faces": faces,
                        "vertex_count": len(vertices),
                        "face_count": len(faces)
                    }
                else:
                    # Read OBJ file content
                    with open(obj_path, 'r') as f:
                        obj_content = f.read()
                    
                    # Encode as base64 for safe transport
                    obj_base64 = base64.b64encode(obj_content.encode()).decode()
                    
                    return {
                        "success": True,
                        "mesh_obj_base64": obj_base64,
                        "vertex_count": len(vertices),
                        "face_count": len(faces)
                    }
            else:
                # Fallback: try to get mesh data directly from output
                if 'pred_vertex' in output:
                    vertices = output['pred_vertex'].cpu().numpy().squeeze().tolist()
                    # Get faces from model
                    faces = model.model.facemodel.face_buf.cpu().numpy().tolist()
                    
                    if return_format == 'json':
                        return {
                            "success": True,
                            "vertices": vertices,
                            "faces": faces
                        }
                    else:
                        obj_string = mesh_to_obj_string(
                            np.array(vertices), 
                            np.array(faces)
                        )
                        obj_base64 = base64.b64encode(obj_string.encode()).decode()
                        return {
                            "success": True,
                            "mesh_obj_base64": obj_base64
                        }
                
                return {"error": "No mesh output generated"}
                
    except Exception as e:
        import traceback
        return {
            "error": str(e),
            "traceback": traceback.format_exc()
        }


# RunPod serverless entry point
runpod.serverless.start({"handler": handler})
