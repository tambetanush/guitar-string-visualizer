import os
import sys
import uuid
import json
import cv2
import subprocess
from flask import Flask, render_template, jsonify, request, Response, send_file

app = Flask(__name__, template_folder='templates')

# Dictionary to keep track of active rendering processes
active_processes = {}

def get_relative_files(folder, extensions):
    """
    Lists files in a local folder that match the given extensions.
    """
    if not os.path.exists(folder):
        return []
    files = []
    for f in os.listdir(folder):
        if any(f.lower().endswith(ext) for ext in extensions):
            # Return relative path format (e.g. Audio/song.mp3)
            files.append(os.path.join(folder, f).replace("\\", "/"))
    return files


@app.route('/')
def index():
    """
    Serves the main studio dashboard page.
    """
    return render_template('index.html')


@app.route('/api/files', methods=['GET'])
def list_workspace_files():
    """
    Lists files available inside Audio, Image, and Video folders.
    """
    audios = get_relative_files('Audio', ['.mp3', '.wav'])
    images = get_relative_files('Image', ['.jpg', '.jpeg', '.png'])
    videos = get_relative_files('Video', ['.mp4'])
    
    return jsonify({
        'audios': audios,
        'images': images,
        'videos': videos
    })


@app.route('/api/render', methods=['POST'])
def trigger_render():
    """
    Launches visualizer.py in a subprocess and registers it in active_processes.
    """
    data = request.json or {}
    
    audio = data.get('audio')
    background = data.get('background')
    background_vertical = data.get('background_vertical')
    output = data.get('output', 'Video/output.mp4')
    orientation = data.get('orientation', 'auto')
    title = data.get('title', '')
    subtitle = data.get('subtitle', '')
    workers = data.get('workers')
    
    string_opacity = data.get('string_opacity', 1.0)
    fade_top = data.get('fade_top', 0.0)
    opacity_top = data.get('opacity_top', 0.0)
    bg_dim = data.get('bg_dim', 0.8)
    vignette_strength = data.get('vignette_strength', 0.4)
    
    string_spacing = data.get('string_spacing', 1.0)
    string_offset_x = data.get('string_offset_x', 0.0)
    string_offset_y = data.get('string_offset_y', 0.0)
    
    fade_left = data.get('fade_left', 0.0)
    opacity_left = data.get('opacity_left', 0.0)
    fade_right = data.get('fade_right', 0.0)
    opacity_right = data.get('opacity_right', 0.0)
    string_direction = data.get('string_direction', 'auto')
    
    output_audio = data.get('output_audio')
    fade_in = data.get('fade_in', 0.0)
    fade_out = data.get('fade_out', 0.0)
    
    # 1. Validation
    if not audio or not background:
        return jsonify({'error': 'Audio and Background files are required.'}), 400
        
    if not os.path.exists(audio):
        return jsonify({'error': f'Audio file not found: {audio}'}), 400
        
    if output_audio and not os.path.exists(output_audio):
        return jsonify({'error': f'Output audio file not found: {output_audio}'}), 400
        
    if not os.path.exists(background):
        return jsonify({'error': f'Background image not found: {background}'}), 400

    # 2. Build visualizer CLI command
    cmd = [
        sys.executable, 'visualizer.py',
        '--audio', audio,
        '--background', background,
        '--output', output,
        '--orientation', orientation,
        '--gui'  # Force clean progress logs every 100 frames
    ]
    
    if background_vertical:
        cmd.extend(['--background-vertical', background_vertical])
        
    if title:
        cmd.extend(['--title', title])
        
    if subtitle:
        cmd.extend(['--subtitle', subtitle])
        
    if workers:
        cmd.extend(['--num-workers', str(workers)])

    if string_opacity is not None:
        cmd.extend(['--string-opacity', str(string_opacity)])

    if fade_top is not None:
        cmd.extend(['--fade-top', str(fade_top)])

    if opacity_top is not None:
        cmd.extend(['--opacity-top', str(opacity_top)])

    if bg_dim is not None:
        cmd.extend(['--bg-dim', str(bg_dim)])

    if vignette_strength is not None:
        cmd.extend(['--vignette-strength', str(vignette_strength)])

    if string_spacing is not None:
        cmd.extend(['--string-spacing', str(string_spacing)])

    if string_offset_x is not None:
        cmd.extend(['--string-offset-x', str(string_offset_x)])

    if string_offset_y is not None:
        cmd.extend(['--string-offset-y', str(string_offset_y)])

    if fade_left is not None:
        cmd.extend(['--fade-left', str(fade_left)])

    if opacity_left is not None:
        cmd.extend(['--opacity-left', str(opacity_left)])

    if fade_right is not None:
        cmd.extend(['--fade-right', str(fade_right)])

    if opacity_right is not None:
        cmd.extend(['--opacity-right', str(opacity_right)])

    if string_direction:
        cmd.extend(['--string-direction', string_direction])

    if output_audio:
        cmd.extend(['--output-audio', output_audio])
    if fade_in is not None:
        cmd.extend(['--fade-in', str(fade_in)])
    if fade_out is not None:
        cmd.extend(['--fade-out', str(fade_out)])

    # 3. Spawn the rendering subprocess (merging stdout/stderr)
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # Line buffered
            universal_newlines=True
        )
    except Exception as e:
        return jsonify({'error': f'Failed to launch visualizer process: {e}'}), 500
        
    process_id = str(uuid.uuid4())
    active_processes[process_id] = {
        'process': process,
        'output_path': output,
        'orientation': orientation
    }
    
    return jsonify({'process_id': process_id})


@app.route('/api/preview', methods=['POST'])
def trigger_preview():
    """
    Generates a single static preview frame of the visualizer using the provided parameters.
    """
    data = request.json or {}
    
    audio = data.get('audio')
    background = data.get('background')
    background_vertical = data.get('background_vertical')
    orientation = data.get('orientation', 'auto')
    title = data.get('title', '')
    subtitle = data.get('subtitle', '')
    
    string_opacity = data.get('string_opacity', 1.0)
    fade_top = data.get('fade_top', 0.0)
    opacity_top = data.get('opacity_top', 0.0)
    bg_dim = data.get('bg_dim', 0.8)
    vignette_strength = data.get('vignette_strength', 0.4)
    
    string_spacing = data.get('string_spacing', 1.0)
    string_offset_x = data.get('string_offset_x', 0.0)
    string_offset_y = data.get('string_offset_y', 0.0)
    
    fade_left = data.get('fade_left', 0.0)
    opacity_left = data.get('opacity_left', 0.0)
    fade_right = data.get('fade_right', 0.0)
    opacity_right = data.get('opacity_right', 0.0)
    string_direction = data.get('string_direction', 'auto')
    
    output_audio = data.get('output_audio')
    fade_in = data.get('fade_in', 0.0)
    fade_out = data.get('fade_out', 0.0)
    
    # 1. Validation
    if not audio or not background:
        return jsonify({'error': 'Audio and Background files are required.'}), 400
        
    if not os.path.exists(audio):
        return jsonify({'error': f'Audio file not found: {audio}'}), 400
        
    if output_audio and not os.path.exists(output_audio):
        return jsonify({'error': f'Output audio file not found: {output_audio}'}), 400
        
    if not os.path.exists(background):
        return jsonify({'error': f'Background image not found: {background}'}), 400

    # Resolve orientation to pass explicitly for preview
    resolved_orientation = orientation
    if orientation == "auto":
        bg_img = cv2.imread(background)
        if bg_img is not None:
            h_bg, w_bg = bg_img.shape[:2]
            resolved_orientation = "vertical" if h_bg > w_bg else "horizontal"
        else:
            resolved_orientation = "vertical"
    elif orientation == "both":
        # Default to vertical preview for dual format
        resolved_orientation = "vertical"
        
    # Save preview file in Video folder
    preview_path = 'Video/preview.png'
    os.makedirs('Video', exist_ok=True)
    
    # 2. Build visualizer CLI command
    cmd = [
        sys.executable, 'visualizer.py',
        '--audio', audio,
        '--background', background,
        '--output', 'Video/dummy.mp4',
        '--orientation', resolved_orientation,
        '--preview-only', preview_path
    ]
    
    if background_vertical and resolved_orientation == "vertical":
        cmd.extend(['--background-vertical', background_vertical])
        
    if title:
        cmd.extend(['--title', title])
        
    if subtitle:
        cmd.extend(['--subtitle', subtitle])
        
    if string_opacity is not None:
        cmd.extend(['--string-opacity', str(string_opacity)])
        
    if fade_top is not None:
        cmd.extend(['--fade-top', str(fade_top)])
        
    if opacity_top is not None:
        cmd.extend(['--opacity-top', str(opacity_top)])
        
    if bg_dim is not None:
        cmd.extend(['--bg-dim', str(bg_dim)])
        
    if vignette_strength is not None:
        cmd.extend(['--vignette-strength', str(vignette_strength)])
        
    if string_spacing is not None:
        cmd.extend(['--string-spacing', str(string_spacing)])
        
    if string_offset_x is not None:
        cmd.extend(['--string-offset-x', str(string_offset_x)])
        
    if string_offset_y is not None:
        cmd.extend(['--string-offset-y', str(string_offset_y)])
        
    if fade_left is not None:
        cmd.extend(['--fade-left', str(fade_left)])
        
    if opacity_left is not None:
        cmd.extend(['--opacity-left', str(opacity_left)])
        
    if fade_right is not None:
        cmd.extend(['--fade-right', str(fade_right)])
        
    if opacity_right is not None:
        cmd.extend(['--opacity-right', str(opacity_right)])

    if string_direction:
        cmd.extend(['--string-direction', string_direction])

    if output_audio:
        cmd.extend(['--output-audio', output_audio])
    if fade_in is not None:
        cmd.extend(['--fade-in', str(fade_in)])
    if fade_out is not None:
        cmd.extend(['--fade-out', str(fade_out)])

    try:
        # Run synchronously as it takes less than 1.5 seconds
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return jsonify({'preview_url': '/api/preview_image', 'msg': res.stdout})
    except Exception as e:
        return jsonify({'error': f'Failed to generate preview frame: {e}'}), 500


@app.route('/api/preview_image')
def serve_preview_image():
    """
    Serves the generated static preview frame image.
    """
    # Prevent caching
    return send_file('Video/preview.png', mimetype='image/png', download_name='preview.png', as_attachment=False)


@app.route('/api/stream_logs/<process_id>', methods=['GET'])
def stream_logs(process_id):
    """
    Streams output logs of visualizer.py using Server-Sent Events (SSE).
    """
    if process_id not in active_processes:
        return Response("process_id not found", status=404)
        
    task = active_processes[process_id]
    process = task['process']
    output_path = task['output_path']
    orientation = task['orientation']
    
    def event_generator():
        # Keep track of actual output path (appends suffix if orientation is 'both')
        actual_output = output_path
        
        while True:
            line = process.stdout.readline()
            if not line:
                break
                
            line_str = line.strip()
            if not line_str:
                continue
                
            # Parse progress tags: e.g. PROGRESS:100:3463
            if line_str.startswith("PROGRESS:"):
                parts = line_str.split(":")
                if len(parts) >= 3:
                    frame = int(parts[1])
                    total = int(parts[2])
                    yield f"data: {json.dumps({'status': 'progress', 'frame': frame, 'total': total})}\n\n"
                    
            # Parse final success message to extract true filename path
            elif "Successfully generated:" in line_str:
                # E.g. "Successfully generated: Video/output_vertical.mp4"
                actual_output = line_str.split("Successfully generated:")[-1].strip()
                yield f"data: {json.dumps({'status': 'log', 'message': line_str})}\n\n"
                
            else:
                yield f"data: {json.dumps({'status': 'log', 'message': line_str})}\n\n"
                
        # Subprocess finished, check return code
        return_code = process.wait()
        
        if return_code == 0:
            yield f"data: {json.dumps({'status': 'success', 'output': actual_output})}\n\n"
        else:
            yield f"data: {json.dumps({'status': 'failed', 'code': return_code})}\n\n"
            
        # Clean up
        active_processes.pop(process_id, None)

    return Response(event_generator(), mimetype='text/event-stream')


if __name__ == '__main__':
    print(">>> Launching Guitar Visualizer Studio on http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False, host='127.0.0.1', port=5000)
