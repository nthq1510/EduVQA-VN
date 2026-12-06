"""Kiểm trạng thái chờ duyệt và lịch sử nhóm nguồn. Mẫu được chọn có chủ đích chỉ phục vụ rà soát nội dung."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path[:0]=[str(CODE),str(CODE/'teacher_aligned')]
from experiment_v4.protocol_audit import proportional_quotas,select_label_audit,split_history_audit

class ReviewProtocolTests(unittest.TestCase):
    """Kiểm tra việc lấy mẫu và ghi nhận kết quả duyệt nhãn, lời giải."""
    def fixture(self):
        """Tạo mười hai mẫu câu hỏi và thông tin ảnh để thử phân tầng khi lấy mẫu."""
        images=[{'image_id':f'i{i}','book_code':'cd' if i%2 else 'kntt','source_status':'partial_match','issues':[]} for i in range(12)]
        rows=[{'id':f'q{i}','split':'train' if i<8 else 'validation','image_id':f'i{i}',
               'question_type':'reading','reading_requirements':['2'],'issues':[],'numeric':None} for i in range(12)]
        return rows,images
    def test_sampling_is_deterministic_disjoint_and_development_only(self):
        """Cùng dữ liệu phát triển phải chọn cùng mẫu và hai nhóm ngẫu nhiên, rủi ro phải tách biệt."""
        rows,images=self.fixture()
        a=select_label_audit(rows,images,4,3,42);b=select_label_audit(rows,images,4,3,42)
        self.assertEqual(a,b);self.assertFalse(a['test_used'])
        self.assertFalse(set(a['random_ids'])&{r['id'] for r in a['risk_cases']})
        self.assertEqual(sum(s['sample'] for s in a['strata']),4)
    def test_test_cannot_enter_label_audit(self):
        """Đưa mẫu Test vào danh sách kiểm tra nhãn phải gây lỗi."""
        rows,images=self.fixture();rows[0]['split']='test'
        with self.assertRaises(ValueError):select_label_audit(rows,images,4,3)
    def test_proportional_sample_keeps_nonempty_strata(self):
        """Khi chia năm suất, tầng hiếm vẫn phải có một suất và tầng phổ biến nhận bốn suất."""
        q=proportional_quotas({'rare':[1],'common':list(range(9))},5)
        self.assertEqual(q,{'rare':1,'common':4})
    def test_real_split_history_reconstructs_without_test_references(self):
        """Lịch sử chia tập phải dựng lại được với 35 nhóm Test mà không chạy lại bài toán tối ưu."""
        report,groups=split_history_audit()
        self.assertEqual(report['release'],'4.3-sgk-fix')
        self.assertEqual(report['counts'],{
            'train':{'qa':625,'images':217,'groups':163},
            'validation':{'qa':131,'images':46,'groups':35},
            'test':{'qa':137,'images':49,'groups':35},
        })
        self.assertEqual(report['allocated_groups'],{'train':164,'validation':35,'test':35})
        self.assertEqual(report['reconstructed_excluded_groups'],66)
        self.assertEqual(report['excluded_in_test'],0)
        self.assertEqual(report['test_groups_with_old_train_records'],15)
        self.assertFalse(report['test_reference_files_parsed']);self.assertFalse(report['milp_rerun'])
        self.assertEqual(sum(g['current_split']=='test' for g in groups),35)
    def test_pending_blind_sheet_is_not_human_approval(self):
        """Phiếu duyệt ẩn danh còn chờ phải có số mục hoàn tất bằng 0 và chưa xác nhận bộ dữ liệu."""
        import expert_review
        entry={'audit_id':'x','qa_id':'q','question':'Q','image_sha256':'f'*64,
               'independent_answer':None,'independent_reasoning':None,'reviewer':None,'reviewed_at':None,'status':'pending'}
        result=expert_review.validate_label_submission([entry],[entry])
        self.assertEqual(result['completed'],0);self.assertFalse(result['approved_dataset'])
    def test_submitted_label_requires_real_completion_fields_and_timezone(self):
        """Phiếu nộp đủ trường và thời gian có múi giờ mới được tính hoàn tất một mục."""
        import expert_review
        template={'audit_id':'x','qa_id':'q','question':'Q','image_sha256':'f'*64}
        entry=dict(template,status='submitted',independent_answer='A',independent_reasoning='R',reviewer='Reviewer',reviewed_at='2026-10-29',
                   prior_involvement_disclosed='Fixture: no prior involvement.',source_consulted='Fixture: no sources consulted.')
        with self.assertRaises(ValueError):expert_review.validate_label_submission([entry],[template])
        entry['reviewed_at']='2026-10-29T12:00:00+07:00'
        result=expert_review.validate_label_submission([entry],[template]);self.assertEqual(result['completed'],1)
        self.assertFalse(result['approved_dataset'])
    def test_blind_identity_cannot_change_during_review(self):
        """Thay câu hỏi có sẵn trên phiếu phải bị phát hiện dù phiếu vẫn đang chờ."""
        import expert_review
        template={'audit_id':'x','qa_id':'q','question':'Q','image_sha256':'f'*64}
        with self.assertRaises(ValueError):expert_review.validate_label_submission([dict(template,question='changed',status='pending')],[template])
    def test_frr_requires_explicit_fact_judgments_and_does_not_repair_alternative(self):
        """Tỉ lệ giữ sự kiện phải dựa trên đánh giá tường minh cho từng sự kiện, kể cả khi có lời giải khác hợp lệ."""
        import expert_review
        ref={'required_visual_fact_ids':['v1','v2']}
        r=expert_review.frr_record(ref,{'v1':'kept','v2':'omitted'},alternative_valid=True)
        self.assertEqual(r['retained_fraction'],.5);self.assertTrue(r['alternative_valid'])
        with self.assertRaises(ValueError):expert_review.frr_record(ref,{'v1':'kept'})
    def test_empty_or_failed_explanation_has_zero_frr(self):
        """Lời giải rỗng hoặc lỗi phải có tỉ lệ giữ sự kiện bằng 0 và không thể khai sự kiện đã được giữ."""
        import expert_review
        r=expert_review.frr_record({'required_visual_fact_ids':['v1']},{'v1':'omitted'},empty_or_failed=True)
        self.assertEqual(r['retained_fraction'],0)
        with self.assertRaises(ValueError):expert_review.frr_record({'required_visual_fact_ids':['v1']},{'v1':'kept'},empty_or_failed=True)

if __name__=='__main__':unittest.main()
