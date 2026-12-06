"""Kiểm bảng đánh giá, số đo và các phép so sánh từ tệp mẫu có kết quả xác định trước."""
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'teacher_aligned'))


class ReportingTests(unittest.TestCase):
    """Kiểm tra cách lập báo cáo từ điểm từng câu, thời gian thực thi và thông tin dữ liệu."""
    def module(self):
        """Xác nhận tệp lập báo cáo tồn tại rồi nạp mô-đun tương ứng."""
        self.assertTrue((CODE/'experiment_v4/reporting.py').is_file(),
                        'Missing reproducible reporting implementation')
        return importlib.import_module('experiment_v4.reporting')

    def rows(self):
        """Tạo ba kết quả xác thực thuộc hai nhóm nguồn với điểm đúng sai biết trước."""
        return [dict(id=i, source_group_id=g, split='test', exact_match=s,
                     canonical_exact_match=s, token_f1=float(s), primary_correct=bool(s),
                     question_type='reading', answer_type='text', book_code='kntt',
                     topic='thermal', error=None)
                for i,g,s in [('a','g1',1),('b','g1',1),('c','g2',0)]]

    def test_bootstrap_qa_weighting_and_repeated_cluster_multiplicity(self):
        """Lấy mẫu lại theo cụm phải tính theo số câu kể cả cụm lặp và cho cùng kết quả với cùng hạt giống."""
        m=self.module(); left=self.rows(); right=[dict(r,exact_match=0) for r in left]
        r=m.paired_cluster_bootstrap(left,right,n_resamples=2000,seed=42)
        self.assertAlmostEqual(r['difference_pp'],200/3)
        self.assertEqual(r['groups'],2)
        self.assertEqual(len(r['replicates_pp']),2000)
        self.assertEqual({round(v,5) for v in r['replicates_pp']},{0.,round(200/3,5),100.})
        self.assertEqual(r,m.paired_cluster_bootstrap(left,right,n_resamples=2000,seed=42))

    def test_bootstrap_aligns_by_id_not_order(self):
        """Đảo thứ tự dòng phải cho chênh lệch và khoảng tin cậy bằng 0 khi ghép đúng mã."""
        m=self.module(); rows=self.rows()
        r=m.paired_cluster_bootstrap(rows,list(reversed(rows)))
        self.assertEqual(r['difference_pp'],0)
        self.assertEqual(r['ci95_pp'],[0,0])

    def test_bootstrap_rejects_wrong_groups_missing_duplicate_ids_and_split(self):
        """Khác nhóm, sai tập hoặc thiếu hay trùng mã phải khiến so sánh theo cặp báo lỗi."""
        m=self.module(); rows=self.rows()
        for bad in [rows[:-1],[rows[0],rows[0],rows[2]],
                    [dict(rows[0],source_group_id='other'),*rows[1:]],
                    [dict(r,split='validation') for r in rows]]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                m.paired_cluster_bootstrap(rows,bad)

    def test_failures_remain_in_group_denominator(self):
        """Câu dự đoán lỗi vẫn phải nằm trong mẫu số và được đếm riêng khi tính điểm theo nhóm."""
        m=self.module(); rows=self.rows();rows[0].update(error='runtime',exact_match=0,
            canonical_exact_match=0,token_f1=0.,primary_correct=False)
        group=m.group_scores(rows,'question_type')[0]
        self.assertEqual(group['n'],3); self.assertEqual(group['failed_n'],1)
        self.assertAlmostEqual(group['strict_em_pct'],100/3)

    def test_nonfinite_and_unzeroed_failed_scores_rejected(self):
        """Điểm không hữu hạn hoặc mẫu lỗi còn điểm dương phải bị từ chối."""
        m=self.module()
        for bad in [dict(self.rows()[0],token_f1=math.nan),
                    dict(self.rows()[0],error='failed')]:
            with self.assertRaises(ValueError):m.group_scores([bad],'question_type')

    def test_dataset_counts_recomputed_instead_of_using_stale_summary(self):
        """Thống kê bộ dữ liệu phải tính lại từ từng mẫu và ghi rõ đơn vị đo độ dài văn bản."""
        m=self.module()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);base=root/'03_DuLieu/THUC_NGHIEM_CHINH';base.mkdir(parents=True)
            (base/'active_experiment_release.json').write_text(json.dumps({'release':'fixture','references_directory':'refs'}))
            (root/'refs').mkdir()
            for split in ['train','validation','test']:
                row=dict(id=split,image_id='im'+split,source_group_id='g'+split,split=split,
                         question='Hai vật?',answer='hai',explanation='Có hai vật.',question_type='reading',answer_type='text')
                (root/'refs'/f'{split}_references.jsonl').write_text(json.dumps(row)+'\n')
            (base/'images.json').write_text(json.dumps({'images':[dict(image_id='im'+s,book_code='kntt') for s in ['train','validation','test']]}))
            (base/'image_topics.json').write_text(json.dumps({'by_image':{'im'+s:{'topic':'thermal'} for s in ['train','validation','test']}}))
            (base/'split_summary.json').write_text('{"train":{"qa":999}}')
            result=m.dataset_inventory(root)
            self.assertEqual([r['qa'] for r in result['splits']], [1,1,1])
            self.assertEqual(result['length_unit'],'NFC whitespace-delimited units; not Vietnamese word segmentation or model tokens')

    def test_artifacts_cannot_silently_overwrite(self):
        """Tạo kết quả ở đường dẫn đã tồn tại phải báo lỗi."""
        m=self.module()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'result';m.new_output(p)
            with self.assertRaises(FileExistsError):m.new_output(p)

    def test_latency_summary_does_not_treat_missing_as_zero(self):
        """Độ trễ bị thiếu phải được đếm riêng và không làm giảm trung vị của các lần đo thành công."""
        m=self.module();s=m.latency_summary([
            {'error':None,'pipeline_latency_ms':10}, {'error':'failed','failure_elapsed_ms':25},
            {'error':None}])
        self.assertEqual(s['n'],3);self.assertEqual(s['successful_measured_n'],1)
        self.assertEqual(s['missing_success_latency_n'],1)
        self.assertEqual(s['p50_ms'],10)

    def test_training_cost_includes_scienceqa_and_never_adds_nested_phases(self):
        """Tổng thời gian huấn luyện phải gồm giai đoạn ScienceQA, tránh cộng lặp pha con và để trống nếu thiếu thành phần."""
        m=self.module();rows=[dict(config=c,origin='training',phase=p,consumed_elapsed_ms=t)
            for c,p,t in [('S1','training_attempt_wall',100),('S2','training_attempt_wall',80),
                          ('S2','checkpoint_io',15),('S3','training_attempt_wall',70)]]
        costs={r['config']:r for r in m.training_costs(rows,['S0','S1','S2','S3'])}
        self.assertEqual(costs['S2']['total_training_attempt_wall_ms'],180)
        self.assertIsNone(costs['S0']['total_training_attempt_wall_ms'])
        costs=m.training_costs(rows[1:],['S2'])
        self.assertIsNone(costs[0]['total_training_attempt_wall_ms'])

    def test_telemetry_records_failed_phase_and_cpu_memory_is_missing(self):
        """Pha chạy lỗi phải được ghi thời lượng và số đo bộ nhớ GPU phải để trống khi chạy trên CPU."""
        self.assertTrue((CODE/'teacher_aligned/telemetry.py').is_file(),'Missing phase telemetry')
        t=importlib.import_module('telemetry')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'phases.jsonl';rec=t.PhaseRecorder(p,attempt='fixture')
            with self.assertRaises(ValueError):
                with rec.phase('generation'):raise ValueError('fixture failure')
            event=json.loads(p.read_text())
            self.assertEqual(event['status'],'failed')
            self.assertGreaterEqual(event['elapsed_ms'],0)
            if event['cuda_available'] is False:
                self.assertIsNone(event['peak_allocated_mb'])

    def fixture_root(self,root):
        """Dựng cây dữ liệu thu nhỏ với câu hỏi, nhóm nguồn và chủ đề ảnh để thử lập báo cáo."""
        m=self.module();base=root/'03_DuLieu/THUC_NGHIEM_CHINH';base.mkdir(parents=True)
        m.write(base/'active_experiment_release.json',{'release':'synthetic_test_only','references_directory':'refs'})
        (root/'refs').mkdir()
        rows=[]
        for split in ['train','validation','test']:
            group_rows=[]
            for i in range(2):
                row=dict(id=split+str(i),image_id='im'+split+str(i),source_group_id='g'+split+str(i),split=split,
                    question='Hai vật?',answer='hai',explanation='Có hai vật.',question_type='reading',answer_type='text')
                group_rows.append(row);rows.append(row)
            (root/'refs'/f'{split}_references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in group_rows))
        m.write(base/'images.json',{'images':[dict(image_id=r['image_id'],book_code='kntt') for r in rows]})
        m.write(base/'image_topics.json',{'by_image':{r['image_id']:{'topic':'thermal'} for r in rows}})
        return rows

    def test_real_evaluator_exports_scores_and_result_report_renders_from_explicit_artifacts(self):
        """Lệnh chấm phải xuất điểm từng câu cho báo cáo và dữ liệu đầu vào không hợp lệ phải bị bác trước khi tạo đích."""
        m=self.module()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);raw=self.fixture_root(root)
            rows=[dict(r,dataset='eduvqa',language='vi',scoring_contract='eduvqa-v4',scoring_policy={})
                  for r in raw if r['split']=='test']
            data=root/'data.json';references=root/'references.json'
            m.write(references,rows)
            m.write(data,[{k:v for k,v in r.items() if k not in ['answer','explanation','answer_type','scoring_policy','scoring_contract']}
                         for r in rows])
            plans={}
            for config in ['S0','S2','S3']:
                pred=root/(config+'.json');metrics=root/(config+'_metrics.json')
                m.write(pred,[dict(id=r['id'],parsed_answer='hai' if config=='S2' else 'ba',
                    parsed_explanation='Có hai vật.',error=None,pipeline_latency_ms=10) for r in reversed(rows)])
                m.write(pred.with_suffix('.run.json'),dict(data_sha256=m.digest(data),split='test',
                    prompt_version='synthetic_fixture',prompt_builder_source_sha256='a'*64,
                    parser_revision='fixture',max_input=384,max_new_tokens=192,answer_only=False,
                    to_vietnamese=True,full_precision_baseline=False,weights_manifest={'fixture':True},
                    translation_model='fixture',translation_revision='b'*40,question_translation_mode='prepared_english',
                    output_translation_policy='fixture',warmup_requests=2,latency_scope='fixture',environment={'CPU':'fixture'}))
                subprocess.run([sys.executable,'-B',str(CODE/'teacher_aligned/evaluate.py'),
                    '--data',str(data),'--references',str(references),'--predictions',str(pred),'--split','test','--output',str(metrics)],
                    check=True,capture_output=True)
                self.assertEqual(len(m.read(metrics)['per_qa']),2)
                plans[config]={'metrics':metrics.name,'predictions':pred.name}
            plan=root/'plan.json';m.write(plan,{'runs':plans})
            m.result_report(plan,root/'report',root=root)
            analysis=m.read(root/'report/analysis.json')
            self.assertEqual([c['difference_pp'] for c in analysis['comparisons']],[100,100])
            self.assertTrue((root/'report/R2_paired_differences.pdf').is_file())
            manifest=m.read(root/'report/manifest.json')
            self.assertTrue(all(m.digest(root/'report'/p)==h for p,h in manifest['output_sha256'].items()))
            # Thay một điều kiện để kiểm việc từ chối so sánh trước khi tạo đầu ra.
            metrics=root/'S3_metrics.json';bad=m.read(metrics);bad['comparison_profile']['max_input']=999;m.write(metrics,bad)
            with self.assertRaisesRegex(ValueError,'Different data'):
                m.result_report(plan,root/'bad_report',root=root)
            self.assertFalse((root/'bad_report').exists())

    def test_predict_requires_live_question_to_match_frozen_input_without_consulting_targets(self):
        """Bản dịch trực tiếp khác câu hỏi đã chốt phải được ghi lỗi chỉ từ đầu vào tiếng Việt."""
        from types import SimpleNamespace
        from unittest.mock import patch
        import predict
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'im';path.write_bytes(b'fixture')
            args=SimpleNamespace(answer_only=False,online_question_translation=True)
            row=dict(id='x',split='test',source_group_id='g',image_path=str(path),
                     image_sha256=self.module().digest(path),question_vi='Hai vat?',question='Two objects?')
            class Translator:
                """Bộ dịch giả tạo câu hỏi khác bản đã lưu để thử phát hiện sai lệch."""
                def translate(self,text,target,kind):
                    """Nhớ văn bản nguồn rồi trả một chuỗi khác câu hỏi đã chốt."""
                    self.text=text
                    return 'DIFFERENT'
            translator=Translator();model=SimpleNamespace(backbone=SimpleNamespace(t5_tokenizer=None))
            with patch.object(predict,'synchronize'):
                result=predict.generate_prediction(row,model,translator,args)
            self.assertIn('differs from frozen',result['error'])
            self.assertEqual(result['error_stage'],'question_translation')
            self.assertNotIn('pipeline_latency_ms',result)
            self.assertIn('failure_elapsed_ms',result)
            self.assertEqual(translator.text,row['question_vi'])

    def test_prediction_direct_timing_does_not_add_cached_translation_time(self):
        """Thời gian dự đoán trực tiếp phải tách khỏi thời gian dịch đã lưu và lần lỗi phải được ghi riêng."""
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        import torch
        import predict
        class Pixels:
            """Ảnh giả dùng trong phép đo thời gian dự đoán."""
            def unsqueeze(self,*args):
                """Trả lại ảnh giả khi ghép thêm chiều lô."""
                return self
            def to(self,*args,**kwargs):
                """Giữ nguyên ảnh giả khi yêu cầu chuyển thiết bị."""
                return self
        class Batch:
            """Lô mã giả có một mẫu dài ba token."""
            input_ids=SimpleNamespace(shape=(1,3));attention_mask=None
            def to(self,*args,**kwargs):
                """Giữ nguyên lô mã khi chuyển sang thiết bị chạy."""
                return self
        class Tokenizer:
            """Bộ mã hóa giả tạo lô cố định và đáp án có lời giải."""
            eos_token_id=1
            def __call__(self,*args,**kwargs):
                """Trả về lô mã có độ dài cố định để mô phỏng mã hóa lời nhắc."""
                return Batch()
            def decode(self,*args,**kwargs):
                """Giải mã thành đáp án hai vật cùng một câu giải thích."""
                return 'Answer: two\nExplanation: Two objects.'
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'image.png';Image.new('RGB',(2,2)).save(path)
            row=dict(id='x',split='validation',source_group_id='g',dataset='eduvqa',question='How many?',
                image_path=str(path),image_sha256=self.module().digest(path),translation_question_ms=999999)
            args=SimpleNamespace(answer_only=False,online_question_translation=False,max_input=384,max_new_tokens=192)
            model=SimpleNamespace(backbone=SimpleNamespace(t5_tokenizer=Tokenizer()),processor=lambda x:Pixels(),
                                  compute_dtype=torch.float32,generate=lambda *a,**k:torch.tensor([[0,2,1]]))
            with patch.object(predict,'synchronize'),patch.object(predict.torch,'autocast',return_value=nullcontext()):
                result=predict.generate_prediction(row,model,None,args)
            self.assertIsNone(result['error'])
            self.assertLess(result['pipeline_latency_ms'],999999)
            self.assertIsNone(result['question_translation_ms'])
            self.assertIn('excludes_question_translation',result['latency_scope'])
            self.assertEqual(result['parsed_answer'],'two')
            # Câu bị cắt là lỗi đầu ra nên nhận điểm 0.
            model.generate=lambda *a,**k:torch.tensor([[0,2,2]])
            with patch.object(predict,'synchronize'),patch.object(predict.torch,'autocast',return_value=nullcontext()):
                result=predict.generate_prediction(row,model,None,args)
            self.assertTrue(result['error']);self.assertEqual(result['parsed_answer'],'')
            self.assertNotIn('pipeline_latency_ms',result)

    def test_level_c_feeds_machine_question_and_blank_image_keeps_size(self):
        """Ở mức C lời nhắc phải dùng câu hỏi dịch máy và thay ảnh bằng ảnh trống phải giữ kích thước gốc."""
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        import torch
        import predict
        class Pixels:
            """Ảnh giả trả về sau khi ghi nhận kích thước và khoảng giá trị điểm ảnh."""
            def unsqueeze(self,*args):
                """Mô phỏng thêm chiều bằng cách trả lại ảnh hiện tại."""
                return self
            def to(self,*args,**kwargs):
                """Mô phỏng chuyển ảnh sang thiết bị tính toán."""
                return self
        class Batch:
            """Lô token giả dùng để chạy thử các mức đầu vào."""
            input_ids=SimpleNamespace(shape=(1,3));attention_mask=None
            def to(self,*args,**kwargs):
                """Trả lại lô hiện tại khi mã dự đoán chuyển thiết bị."""
                return self
        class Tokenizer:
            """Bộ mã hóa giả lưu lời nhắc để xác định nguồn câu hỏi."""
            eos_token_id=1
            def __call__(self,prompt,**kwargs):
                """Lưu lời nhắc rồi trả lô token dùng cho bước sinh."""
                self.prompt=prompt;return Batch()
            def decode(self,*args,**kwargs):
                """Trả về đáp án hai vật kèm lời giải để thử tách trường."""
                return 'Answer: two\nExplanation: Two objects.'
        class Translator:
            """Bộ dịch giả đánh dấu ngôn ngữ đích trong kết quả."""
            def translate(self,text,target,kind):
                """Ghép tên ngôn ngữ đích với văn bản đầu vào để nhận biết chiều dịch."""
                return f'{target}:{text}'
        seen=[]
        def processor(image):
            """Ghi kích thước và cực trị từng kênh ảnh trước khi trả đối tượng điểm ảnh giả."""
            seen.append((image.size,image.getextrema()));return Pixels()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'image.png';Image.new('RGB',(5,3),(10,20,30)).save(path)
            row=dict(id='x',split='validation',source_group_id='g',dataset='eduvqa',question='Reviewed question?',
                question_vi='Hai vat?',image_path=str(path),image_sha256=self.module().digest(path))
            tokenizer=Tokenizer()
            model=SimpleNamespace(backbone=SimpleNamespace(t5_tokenizer=tokenizer),processor=processor,
                                  compute_dtype=torch.float32,generate=lambda *a,**k:torch.tensor([[0,2,1]]))
            args=SimpleNamespace(answer_only=False,online_question_translation=False,machine_question_translation=True,
                                 image_condition='blank',max_input=384,max_new_tokens=192)
            with patch.object(predict,'synchronize'),patch.object(predict.torch,'autocast',return_value=nullcontext()):
                result=predict.generate_prediction(row,model,Translator(),args)
            self.assertIsNone(result['error'])
            # Mô hình phải nhận chính bản dịch máy để phép đo phản ánh cả sai số dịch.
            self.assertEqual(result['question_machine_en'],'English:Hai vat?')
            self.assertIn('English:Hai vat?',tokenizer.prompt)
            self.assertNotIn('Reviewed question?',tokenizer.prompt)
            self.assertIsNotNone(result['question_translation_ms'])
            self.assertEqual(result['image_condition'],'blank_same_size_white')
            self.assertEqual(seen[-1],((5,3),((255,255),(255,255),(255,255))))
            self.assertEqual(result['parsed_answer'],'Vietnamese:two')
            # Đầu vào mặc định giữ ảnh thật.
            args=SimpleNamespace(answer_only=False,online_question_translation=False,max_input=384,max_new_tokens=192)
            with patch.object(predict,'synchronize'),patch.object(predict.torch,'autocast',return_value=nullcontext()):
                result=predict.generate_prediction(row,model,None,args)
            self.assertEqual(result['image_condition'],'original')
            self.assertEqual(seen[-1],((5,3),((10,10),(20,20),(30,30))))
            self.assertIn('Reviewed question?',tokenizer.prompt)

    def test_evaluator_rejects_english_fallback_labelled_as_vietnamese(self):
        """Bản tiếng Anh gắn nhãn đầu ra tiếng Việt phải bị từ chối trước khi ghi tệp điểm."""
        m=self.module()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data.json';pred=root/'pred.json'
            m.write(data,[dict(id='x',dataset='eduvqa',split='test',language='en',answer='two',
                answer_type='text',source_group_id='g',scoring_contract='eduvqa-v4')])
            m.write(pred,[dict(id='x',parsed_answer='two',error=None)])
            result=subprocess.run([sys.executable,'-B',str(CODE/'teacher_aligned/evaluate.py'),
                '--data',str(data),'--predictions',str(pred),'--split','test','--output',str(root/'metrics.json')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('no English fallback',result.stderr)
            self.assertFalse((root/'metrics.json').exists())


if __name__=='__main__':unittest.main()
