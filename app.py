import os
import json
import argparse
from datetime import datetime, timedelta
from flask import Flask, request, render_template, send_file, jsonify
from werkzeug.utils import secure_filename
import whisper
import ffmpeg
import re

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'mp3', 'mp4'}
app.config['HISTORY_FILE'] = 'history.json'
app.config['TEST_MODE'] = False  # 测试模式标志

# 创建必要的目录
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# 如果历史记录文件不存在则创建
if not os.path.exists(app.config['HISTORY_FILE']):
    with open(app.config['HISTORY_FILE'], 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False)

# 存储不同模型的实例
models = {}


def load_history():
    """读取历史记录"""
    try:
        with open(app.config['HISTORY_FILE'], 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_history(history):
    """保存历史记录"""
    with open(app.config['HISTORY_FILE'], 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def add_history_entry(entry, max_entries=100):
    """添加历史记录（保留最新 max_entries 条）"""
    history = load_history()
    history.insert(0, entry)
    history = history[:max_entries]
    save_history(history)

def load_model(model_size="small"):
    """加载指定大小的Whisper模型"""
    global models
    if model_size not in models:
        print(f"正在加载Whisper模型: {model_size}...")
        models[model_size] = whisper.load_model(model_size)
        print(f"模型 {model_size} 加载完成")
    return models[model_size]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def prepare_audio_file(source_path):
    """
    如果是 MP4 文件，先提取音频为 WAV；否则直接返回原路径
    返回 (audio_path, is_temp)
    """
    ext = os.path.splitext(source_path)[1].lower()
    if ext != '.mp4':
        return source_path, False

    wav_path = f"{os.path.splitext(source_path)[0]}.wav"
    try:
        (
            ffmpeg
            .input(source_path)
            .output(
                wav_path,
                acodec='pcm_s16le',
                ac=1,
                ar='16000'
            )
            .overwrite_output()
            .run(quiet=True)
        )
        print(f"已从 MP4 提取音频到: {wav_path}")
        return wav_path, True
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode('utf-8') if exc.stderr else str(exc)
        raise RuntimeError(f"MP4 转音频失败: {stderr}") from exc

def format_timestamp(seconds):
    """将秒数转换为SRT时间格式 (HH:MM:SS,mmm)"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = int((td.total_seconds() - total_seconds) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"

def format_timestamp_lrc(seconds):
    """将秒数转换为LRC时间格式 [MM:SS.xx]"""
    total_seconds = int(seconds)
    minutes, secs = divmod(total_seconds, 60)
    centiseconds = int((seconds - total_seconds) * 100)  # 百分之一秒
    return f"[{minutes:02d}:{secs:02d}.{centiseconds:02d}]"

def generate_mock_srt(output_srt_path, duration_seconds=60):
    """生成模拟的SRT文件用于测试"""
    print(f"[测试模式] 生成模拟SRT文件: {output_srt_path}")
    segments = [
        (0, 5, "Hello, this is a test transcription."),
        (5, 10, "This is the second segment for testing."),
        (10, 15, "The third segment demonstrates word-level timing."),
        (15, 20, "Testing continues with more sample text."),
        (20, 25, "This is a mock transcription for development."),
    ]
    
    with open(output_srt_path, 'w', encoding='utf-8') as f:
        for i, (start, end, text) in enumerate(segments, 1):
            start_time = format_timestamp(start)
            end_time = format_timestamp(end)
            f.write(f"{i}\n")
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{text}\n\n")
    
    return output_srt_path

def transcribe_to_srt(audio_path, output_srt_path, model_size="small", language=None, word_timestamps=False):
    """使用Whisper转录音频并生成SRT文件"""
    # 测试模式：快速生成模拟文件
    if app.config.get('TEST_MODE', False):
        return generate_mock_srt(output_srt_path)
    
    model = load_model(model_size)
    
    print(f"开始转录: {audio_path} (使用模型: {model_size}, 语言: {language or '自动检测'}, 逐字: {word_timestamps})")
    # 如果language为空字符串，设置为None让Whisper自动检测
    if language == "":
        language = None
    result = model.transcribe(audio_path, language=language, word_timestamps=word_timestamps)
    
    print("转录完成，生成SRT文件...")
    with open(output_srt_path, 'w', encoding='utf-8') as f:
        if word_timestamps and 'words' in result.get('segments', [{}])[0] if result.get('segments') else {}:
            # 逐字模式：为每个词生成一行
            subtitle_index = 1
            for segment in result['segments']:
                if 'words' in segment and segment['words']:
                    for word_info in segment['words']:
                        word = word_info.get('word', '').strip()
                        start = word_info.get('start', 0)
                        end = word_info.get('end', 0)
                        if word:  # 只处理非空词
                            start_time = format_timestamp(start)
                            end_time = format_timestamp(end)
                            f.write(f"{subtitle_index}\n")
                            f.write(f"{start_time} --> {end_time}\n")
                            f.write(f"{word}\n\n")
                            subtitle_index += 1
                else:
                    # 如果没有words信息，回退到段落模式
                    start_time = format_timestamp(segment['start'])
                    end_time = format_timestamp(segment['end'])
                    text = segment['text'].strip()
                    f.write(f"{subtitle_index}\n")
                    f.write(f"{start_time} --> {end_time}\n")
                    f.write(f"{text}\n\n")
                    subtitle_index += 1
        else:
            # 普通模式：按段落生成
            for i, segment in enumerate(result['segments'], 1):
                start_time = format_timestamp(segment['start'])
                end_time = format_timestamp(segment['end'])
                text = segment['text'].strip()
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")
    
    print(f"SRT文件已保存: {output_srt_path}")
    return output_srt_path

def srt_to_lrc(srt_path, lrc_path):
    """将SRT格式转换为LRC格式"""
    print(f"开始转换SRT到LRC: {srt_path}")
    
    with open(srt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 解析SRT文件
    segments = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # 检查是否是序号行
        if line.isdigit():
            # 下一行应该是时间轴
            if i + 1 < len(lines):
                time_line = lines[i + 1].strip()
                if '-->' in time_line:
                    time_parts = time_line.split(' --> ')
                    start_time_str = time_parts[0]
                    # 收集文本内容（可能多行）
                    text_lines = []
                    j = i + 2
                    while j < len(lines) and lines[j].strip() and not lines[j].strip().isdigit():
                        text_lines.append(lines[j].strip())
                        j += 1
                    text = ' '.join(text_lines)
                    
                    # 将SRT时间格式转换为秒数
                    time_parts = start_time_str.split(':')
                    hours = int(time_parts[0])
                    minutes = int(time_parts[1])
                    secs_parts = time_parts[2].split(',')
                    seconds = int(secs_parts[0])
                    milliseconds = int(secs_parts[1])
                    
                    total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0
                    
                    segments.append((total_seconds, text))
                    i = j
                    continue
        i += 1
    
    # 写入LRC文件
    with open(lrc_path, 'w', encoding='utf-8') as f:
        for total_seconds, text in segments:
            lrc_time = format_timestamp_lrc(total_seconds)
            f.write(f"{lrc_time}{text}\n")
    
    print(f"LRC文件已保存: {lrc_path}")
    return lrc_path

def generate_mock_word_files(base_name, output_folder):
    """生成模拟的逐字版本文件用于测试"""
    print(f"[测试模式] 生成模拟逐字文件: {base_name}")
    word_srt_path = os.path.join(output_folder, f"{base_name}_word.srt")
    word_lrc_path = os.path.join(output_folder, f"{base_name}_word.lrc")
    
    # 模拟逐字数据
    words = [
        (0.0, 0.5, "Hello"),
        (0.5, 1.0, "this"),
        (1.0, 1.3, "is"),
        (1.3, 1.6, "a"),
        (1.6, 2.2, "test"),
        (2.2, 2.8, "transcription"),
    ]
    
    # 生成逐字SRT
    with open(word_srt_path, 'w', encoding='utf-8') as f:
        for i, (start, end, word) in enumerate(words, 1):
            start_time = format_timestamp(start)
            end_time = format_timestamp(end)
            f.write(f"{i}\n")
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{word}\n\n")
    
    # 生成逐字LRC
    with open(word_lrc_path, 'w', encoding='utf-8') as f:
        for start, _, word in words:
            lrc_time = format_timestamp_lrc(start)
            f.write(f"{lrc_time}{word}\n")
    
    return word_srt_path, word_lrc_path

def transcribe_to_word_level_files(audio_path, base_name, output_folder, model_size="small", language=None):
    """生成逐字版本的SRT和LRC文件"""
    # 测试模式：快速生成模拟文件
    if app.config.get('TEST_MODE', False):
        return generate_mock_word_files(base_name, output_folder)
    
    model = load_model(model_size)
    
    print(f"开始逐字转录: {audio_path} (使用模型: {model_size}, 语言: {language or '自动检测'}, 逐字: True)")
    if language == "":
        language = None
    result = model.transcribe(audio_path, language=language, word_timestamps=True)
    
    # 生成逐字SRT
    word_srt_path = os.path.join(output_folder, f"{base_name}_word.srt")
    word_lrc_path = os.path.join(output_folder, f"{base_name}_word.lrc")
    
    subtitle_index = 1
    word_segments = []
    
    with open(word_srt_path, 'w', encoding='utf-8') as f:
        for segment in result['segments']:
            if 'words' in segment and segment['words']:
                for word_info in segment['words']:
                    word = word_info.get('word', '').strip()
                    start = word_info.get('start', 0)
                    end = word_info.get('end', 0)
                    if word:  # 只处理非空词
                        start_time = format_timestamp(start)
                        end_time = format_timestamp(end)
                        f.write(f"{subtitle_index}\n")
                        f.write(f"{start_time} --> {end_time}\n")
                        f.write(f"{word}\n\n")
                        word_segments.append((start, word))
                        subtitle_index += 1
    
    # 生成逐字LRC
    with open(word_lrc_path, 'w', encoding='utf-8') as f:
        for start_seconds, word in word_segments:
            lrc_time = format_timestamp_lrc(start_seconds)
            f.write(f"{lrc_time}{word}\n")
    
    print(f"逐字文件已保存: {word_srt_path}, {word_lrc_path}")
    return word_srt_path, word_lrc_path

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files:
        return jsonify({'error': '没有文件被上传'}), 400
    
    files = request.files.getlist('files')
    if not files or files[0].filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    # 获取用户选择的模型大小，默认为small
    model_size = request.form.get('model_size', 'small')
    if model_size not in ['small', 'medium']:
        model_size = 'small'
    
    # 获取用户选择的语言，默认为英文
    language = request.form.get('language', 'en')
    if language == 'auto':
        language = None  # None表示自动检测语言
    
    # 获取是否启用逐字功能
    word_level_param = request.form.get('word_level', 'false')
    word_level = word_level_param.lower() == 'true'
    print(f"接收到的逐字功能参数: '{word_level_param}' -> {word_level}")
    
    results = []
    processed_filenames = {}  # 用于跟踪已处理的文件名，避免冲突
    valid_files = [f for f in files if f and allowed_file(f.filename)]
    total_files = len(valid_files)
    
    for idx, file in enumerate(valid_files, 1):
        original_filename = file.filename
        filename = secure_filename(original_filename)
        
        # 如果文件名为空，跳过
        if not filename:
            results.append({
                'original': original_filename,
                'status': 'error',
                'error': '无效的文件名'
            })
            continue
        
        # 处理文件名冲突：如果文件名已存在，添加序号
        base_name = os.path.splitext(filename)[0]
        if not base_name:
            base_name = "audio"
        
        # 检查文件名是否已使用，如果已使用则添加序号
        counter = 1
        unique_base_name = base_name
        while unique_base_name in processed_filenames:
            unique_base_name = f"{base_name}_{counter}"
            counter += 1
        
        processed_filenames[unique_base_name] = True
        
        # 保存上传的文件
        upload_filename = f"{unique_base_name}{os.path.splitext(filename)[1]}"
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], upload_filename)
        
        temp_audio_path = None

        try:
            file.save(upload_path)
            print(f"[{idx}/{total_files}] 文件已保存: {original_filename} -> {upload_path}")

            audio_path, created_temp = prepare_audio_file(upload_path)
            if created_temp:
                temp_audio_path = audio_path

            # 转录为SRT
            srt_filename = f"{unique_base_name}.srt"
            srt_path = os.path.join(app.config['OUTPUT_FOLDER'], srt_filename)
            print(f"开始转录: {original_filename} -> {srt_filename} (逐字功能: {'已启用' if word_level else '未启用'})")
            transcribe_to_srt(audio_path, srt_path, model_size, language, word_timestamps=False)

            # 转换为LRC
            lrc_filename = f"{unique_base_name}.lrc"
            lrc_path = os.path.join(app.config['OUTPUT_FOLDER'], lrc_filename)
            srt_to_lrc(srt_path, lrc_path)
            
            result_entry = {
                'original': original_filename,
                'srt': srt_filename,
                'lrc': lrc_filename,
                'status': 'success'
            }
            
            # 如果启用逐字功能，生成逐字版本
            if word_level:
                print(f"开始生成逐字版本: {original_filename}")
                word_srt_path, word_lrc_path = transcribe_to_word_level_files(
                    audio_path, unique_base_name, app.config['OUTPUT_FOLDER'], model_size, language
                )
                word_srt_filename = os.path.basename(word_srt_path)
                word_lrc_filename = os.path.basename(word_lrc_path)
                result_entry['word_srt'] = word_srt_filename
                result_entry['word_lrc'] = word_lrc_filename
                print(f"✓ [{idx}/{total_files}] 文件处理完成（含逐字版本）: {original_filename}")
            else:
                print(f"✓ [{idx}/{total_files}] 文件处理完成: {original_filename} -> {srt_filename}, {lrc_filename}")
            
            results.append(result_entry)

            history_entry = {
                'original': original_filename,
                'stored_base': unique_base_name,
                'srt': srt_filename,
                'lrc': lrc_filename,
                'model_size': model_size,
                'language': language or 'auto',
                'word_level': word_level,
                'timestamp': datetime.utcnow().isoformat() + 'Z'
            }
            if word_level:
                history_entry['word_srt'] = result_entry.get('word_srt')
                history_entry['word_lrc'] = result_entry.get('word_lrc')
            add_history_entry(history_entry)
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            print(f"✗ [{idx}/{total_files}] 处理文件 {original_filename} 时出错: {error_msg}")
            print(traceback.format_exc())
            results.append({
                'original': original_filename,
                'status': 'error',
                'error': error_msg
            })
        finally:
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                    print(f"已删除临时音频文件: {temp_audio_path}")
                except OSError:
                    pass
    
    print(f"批量处理完成，共处理 {len(results)} 个文件，成功 {sum(1 for r in results if r['status'] == 'success')} 个")
    return jsonify({'results': results})

@app.route('/download/<filename>')
def download_file(filename):
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    return jsonify({'error': '文件不存在'}), 404


@app.route('/history', methods=['GET'])
def get_history():
    """返回历史处理记录"""
    limit = request.args.get('limit')
    history = load_history()

    if limit:
        try:
            limit = int(limit)
            history = history[:max(limit, 0)]
        except ValueError:
            pass

    return jsonify({'history': history})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MP3/MP4转歌词工具 - Whisper转录服务')
    parser.add_argument('-p', '--port', type=int, default=5000, help='指定服务端口（默认: 5000）')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='指定服务主机（默认: 0.0.0.0）')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--test', action='store_true', help='启用测试模式（跳过实际转录，快速生成模拟文件）')
    args = parser.parse_args()
    
    # 设置测试模式
    if args.test:
        app.config['TEST_MODE'] = True
        print("⚠️  测试模式已启用 - 将跳过实际转录，快速生成模拟文件")
    
    print(f"正在启动服务...")
    print(f"主机: {args.host}")
    print(f"端口: {args.port}")
    print(f"调试模式: {args.debug}")
    print(f"测试模式: {app.config.get('TEST_MODE', False)}")
    print(f"访问地址: http://{args.host if args.host != '0.0.0.0' else 'localhost'}:{args.port}")
    
    app.run(debug=args.debug, host=args.host, port=args.port)

