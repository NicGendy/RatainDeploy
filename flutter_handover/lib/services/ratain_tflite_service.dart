import 'dart:io';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class RataInTFLiteService {
  Interpreter? _interpreter;
  List<int> _inputShape = [1, 640, 640, 3];
  List<int> _outputShape = [1, 16, 8400];

  static const int inputSize = 640;
  static const double defaultConfThreshold = 0.35;

  // Urutan 12 kelas WAJIB identik dengan RDDES_v4 pada backend FastAPI
  static const List<String> classNames = [
    'Alligator_Cracking_Ringan', 'Alligator_Cracking_Sedang', 'Alligator_Cracking_Berat',
    'Lateral_Cracking_Ringan', 'Lateral_Cracking_Sedang', 'Lateral_Cracking_Berat',
    'Longitudinal_Cracking_Ringan', 'Longitudinal_Cracking_Sedang', 'Longitudinal_Cracking_Berat',
    'Pothole_Ringan', 'Pothole_Sedang', 'Pothole_Berat'
  ];

  Future<void> loadModel() async {
    final options = InterpreterOptions()..threads = 2;
    _interpreter = await Interpreter.fromAsset(
      'assets/models/RataIn_yolo11s_mobile.tflite',
      options: options,
    );
    _inputShape = _interpreter!.getInputTensor(0).shape;
    _outputShape = _interpreter!.getOutputTensor(0).shape;
  }

  /// Mengubah objek gambar menjadi matriks Float32 ternormalisasi [0.0 - 1.0]
  static Float32List imageToFloat32List(img.Image srcImage, {bool channelLast = true}) {
    final resized = img.copyResize(srcImage, width: inputSize, height: inputSize);
    final buffer = Float32List(1 * inputSize * inputSize * 3);
    int idx = 0;

    if (channelLast) {
      // Format BHWC: [1, 640, 640, 3]
      for (int y = 0; y < inputSize; y++) {
        for (int x = 0; x < inputSize; x++) {
          final pixel = resized.getPixel(x, y);
          buffer[idx++] = pixel.r / 255.0;
          buffer[idx++] = pixel.g / 255.0;
          buffer[idx++] = pixel.b / 255.0;
        }
      }
    } else {
      // Format BCHW: [1, 3, 640, 640]
      for (int c = 0; c < 3; c++) {
        for (int y = 0; y < inputSize; y++) {
          for (int x = 0; x < inputSize; x++) {
            final pixel = resized.getPixel(x, y);
            final val = (c == 0) ? pixel.r : (c == 1 ? pixel.g : pixel.b);
            buffer[idx++] = val / 255.0;
          }
        }
      }
    }
    return buffer;
  }

  List> runLocalInference(File imageFile) {
    if (_interpreter == null) {
      throw StateError('Model TFLite belum dimuat. Panggil loadModel() terlebih dahulu.');
    }

    final bytes = imageFile.readAsBytesSync();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw const FormatException('Berkas gambar rusak atau tidak dapat dibaca.');
    }

    final bool isChannelLast = (_inputShape.length == 4 && _inputShape[3] == 3);
    final flatBuffer = imageToFloat32List(decoded, channelLast: isChannelLast);
    final inputTensor = isChannelLast
        ? flatBuffer.reshape([1, inputSize, inputSize, 3])
        : flatBuffer.reshape([1, 3, inputSize, inputSize]);

    final int dim1 = _outputShape[1];
    final int dim2 = _outputShape[2];
    final outputTensor = List.generate(
      1,
      (_) => List.generate(dim1, (_) => List<double>.filled(dim2, 0.0)),
    );

    _interpreter!.run(inputTensor, outputTensor);

    final List> candidates = [];
    final bool isChannelsFirstOut = (dim1 == 16 && dim2 == 8400);

    for (int i = 0; i < 8400; i++) {
      double maxScore = -1.0;
      int bestClassId = 0;

      for (int c = 0; c < 12; c++) {
        final double score = isChannelsFirstOut
            ? outputTensor[0][4 + c][i]
            : outputTensor[0][i][4 + c];
        if (score > maxScore) {
          maxScore = score;
          bestClassId = c;
        }
      }

      if (maxScore >= defaultConfThreshold) {
        double cx = isChannelsFirstOut ? outputTensor[0][0][i] : outputTensor[0][i][0];
        double cy = isChannelsFirstOut ? outputTensor[0][1][i] : outputTensor[0][i][1];
        double w  = isChannelsFirstOut ? outputTensor[0][2][i] : outputTensor[0][i][2];
        double h  = isChannelsFirstOut ? outputTensor[0][3][i] : outputTensor[0][i][3];

        if (cx <= 1.0 && cy <= 1.0 && w <= 1.0 && h <= 1.0) {
          cx *= inputSize;
          cy *= inputSize;
          w *= inputSize;
          h *= inputSize;
        }

        candidates.add({
          'class_id': bestClassId,
          'label': classNames[bestClassId],
          'confidence': maxScore,
          'bbox_640': <double>[
            (cx - w / 2.0).clamp(0.0, inputSize.toDouble()),
            (cy - h / 2.0).clamp(0.0, inputSize.toDouble()),
            (cx + w / 2.0).clamp(0.0, inputSize.toDouble()),
            (cy + h / 2.0).clamp(0.0, inputSize.toDouble()),
          ],
        });
      }
    }
    return candidates;
  }

  void dispose() {
    _interpreter?.close();
  }
}
