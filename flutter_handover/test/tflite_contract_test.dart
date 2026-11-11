import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import '../lib/services/ratain_tflite_service.dart';
import '../lib/services/ratain_hybrid_repository.dart';

void main() {
  group('Pengujian Kontrak I/O Mobile TFLite Rata.In', () {
    test('1. Verifikasi 12 kelas komposit sesuai skema RDDES_v4', () {
      expect(RataInTFLiteService.classNames.length, equals(12));
      expect(RataInTFLiteService.classNames[0], equals('Alligator_Cracking_Ringan'));
      expect(RataInTFLiteService.classNames[3], equals('Lateral_Cracking_Ringan'));
      expect(RataInTFLiteService.classNames[6], equals('Longitudinal_Cracking_Ringan'));
      expect(RataInTFLiteService.classNames[11], equals('Pothole_Berat'));
    });

    test('2. Verifikasi dimensi matriks input (1*640*640*3 = 1.228.800 elemen) & normalisasi [0.0, 1.0]', () {
      final dummyImg = img.Image(width: 1280, height: 720);
      img.fill(dummyImg, color: img.ColorRgb8(128, 64, 255));

      final tensorBuffer = RataInTFLiteService.imageToFloat32List(dummyImg, channelLast: true);
      expect(tensorBuffer.length, equals(1 * 640 * 640 * 3));
      expect(tensorBuffer.first, inInclusiveRange(0.0, 1.0));
      expect(tensorBuffer.last, inInclusiveRange(0.0, 1.0));
    });

    test('3. Verifikasi Class-Agnostic NMS menghapus kotak ganda yang bertumpuk', () {
      final overlappingCandidates = >[
        {
          'class_id': 11,
          'label': 'Pothole_Berat',
          'confidence': 0.85,
          'bbox_640': <double>[100.0, 100.0, 300.0, 300.0],
        },
        {
          'class_id': 10,
          'label': 'Pothole_Sedang',
          'confidence': 0.65,
          'bbox_640': <double>[105.0, 105.0, 295.0, 295.0], // Bertumpuk di lubang yang sama
        },
      ];

      final filtered = RataInHybridRepository.applyClassAgnosticNMS(
        overlappingCandidates,
        iouThreshold: 0.50,
      );
      expect(filtered.length, equals(1));
      expect(filtered.first['label'], equals('Pothole_Berat'));
    });
  });
}
