import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'package:http/http.dart' as http;
import 'ratain_tflite_service.dart';

class RataInHybridRepository {
  final String cloudBaseUrl;
  final RataInTFLiteService localTfliteService;
  final Duration apiTimeout;

  static const Map<String, int> severityWeights = {
    'Ringan': 1,
    'Sedang': 3,
    'Berat': 5,
  };

  RataInHybridRepository({
    required this.cloudBaseUrl,
    required this.localTfliteService,
    this.apiTimeout = const Duration(seconds: 8),
  });

  /// Utamakan Cloud API (Render), Fallback otomatis ke TFLite Lokal jika offline/timeout
  Future> analyzeRoadImage(File imageFile) async {
    try {
      return await _callCloudApi(imageFile);
    } catch (cloudError) {
      return _runOfflineFallback(imageFile, cloudError.toString());
    }
  }

  Future> _callCloudApi(File imageFile) async {
    final uri = Uri.parse('$cloudBaseUrl/v1/detect?conf=0.35&iou=0.50');
    final request = http.MultipartRequest('POST', uri);
    request.files.add(await http.MultipartFile.fromPath('file', imageFile.path));

    final streamedResponse = await request.send().timeout(apiTimeout);
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode != 200) {
      throw HttpException('Cloud API mengembalikan status ${response.statusCode}');
    }

    final Map<String, dynamic> data = jsonDecode(response.body) as Map<String, dynamic>;
    data['execution_mode'] = 'ONLINE_CLOUD_ONNX';
    return data;
  }

  Map<String, dynamic> _runOfflineFallback(File imageFile, String fallbackReason) {
    final sw = Stopwatch()..start();
    final List> rawCandidates = localTfliteService.runLocalInference(imageFile);
    final List> filteredDetections = applyClassAgnosticNMS(
      rawCandidates,
      iouThreshold: 0.50,
    );
    sw.stop();

    final Map<String, int> counts = {'Ringan': 0, 'Sedang': 0, 'Berat': 0};
    int priorityScore = 0;
    final List> formattedDetections = [];

    for (final item in filteredDetections) {
      final String compLabel = item['label'] as String;
      final int lastUnderscore = compLabel.lastIndexOf('_');
      final String dmgType = compLabel.substring(0, lastUnderscore).replaceAll('_', ' ');
      final String sevLevel = compLabel.substring(lastUnderscore + 1);
      final int weight = severityWeights[sevLevel] ?? 1;

      counts[sevLevel] = (counts[sevLevel] ?? 0) + 1;
      priorityScore += weight;

      final List<double> box = List<double>.from(item['bbox_640'] as List);
      final double areaPx = math.max(0.0, box[2] - box[0]) * math.max(0.0, box[3] - box[1]);

      formattedDetections.add({
        'class_id': item['class_id'],
        'composite_label': compLabel,
        'damage_type': dmgType,
        'severity_level': sevLevel,
        'confidence': double.parse((item['confidence'] as double).toStringAsFixed(4)),
        'priority_weight': weight,
        'bbox': {
          'x1': box[0],
          'y1': box[1],
          'x2': box[2],
          'y2': box[3],
          'area_px': double.parse(areaPx.toStringAsFixed(2)),
        }
      });
    }

    String urgency = 'Kondisi Jalan Normal';
    if ((counts['Berat'] ?? 0) > 0 || priorityScore >= 8) {
      urgency = 'Perbaikan Segera (Prioritas Tinggi)';
    } else if ((counts['Sedang'] ?? 0) > 0 || priorityScore >= 3) {
      urgency = 'Jadwalkan Pemeliharaan (Prioritas Sedang)';
    } else if (priorityScore > 0) {
      urgency = 'Pantau Berkala (Prioritas Rendah)';
    }

    return {
      'status': 'success',
      'execution_mode': 'OFFLINE_ON_DEVICE_LITERT',
      'fallback_reason': fallbackReason,
      'model_version': 'RataIn-YOLO11s-v4-LiteRT',
      'image_resolution': {'width': 640, 'height': 640},
      'inference_time_ms': sw.elapsedMilliseconds.toDouble(),
      'summary': {
        'total_defects': formattedDetections.length,
        'severity_counts': counts,
        'priority_score': priorityScore,
        'urgency_status': urgency,
      },
      'detections': formattedDetections,
    };
  }

  /// Class-Agnostic Non-Maximum Suppression (NMS) di sisi Mobile
  static List> applyClassAgnosticNMS(
    List> boxes, {
    double iouThreshold = 0.50,
  }) {
    if (boxes.isEmpty) return [];
    final List> sorted = List>.from(boxes)
      ..sort((a, b) => (b['confidence'] as double).compareTo(a['confidence'] as double));

    final List> selected = [];
    final List<bool> active = List<bool>.filled(sorted.length, true);

    for (int i = 0; i < sorted.length; i++) {
      if (!active[i]) continue;
      selected.add(sorted[i]);
      final List<double> boxA = List<double>.from(sorted[i]['bbox_640'] as List);

      for (int j = i + 1; j < sorted.length; j++) {
        if (!active[j]) continue;
        final List<double> boxB = List<double>.from(sorted[j]['bbox_640'] as List);
        if (calculateIoU(boxA, boxB) > iouThreshold) {
          active[j] = false;
        }
      }
    }
    return selected;
  }

  static double calculateIoU(List<double> a, List<double> b) {
    final double xA = math.max(a[0], b[0]);
    final double yA = math.max(a[1], b[1]);
    final double xB = math.min(a[2], b[2]);
    final double yB = math.min(a[3], b[3]);

    final double interW = math.max(0.0, xB - xA);
    final double interH = math.max(0.0, yB - yA);
    final double interArea = interW * interH;
    if (interArea <= 0.0) return 0.0;

    final double areaA = (a[2] - a[0]) * (a[3] - a[1]);
    final double areaB = (b[2] - b[0]) * (b[3] - b[1]);
    return interArea / (areaA + areaB - interArea + 1e-6);
  }
}
