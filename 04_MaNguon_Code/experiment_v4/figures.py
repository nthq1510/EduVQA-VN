"""Vẽ biểu đồ từ các quan sát được cung cấp và lưu hình để đối chiếu với bảng kết quả."""
from contextlib import contextmanager
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = ['#0072B2','#D55E00','#009E73','#CC79A7']
MARKERS = ['o','s','^','D']
SPLITS = ['train','validation','test']


@contextmanager
def style():
    """Áp dụng cùng kiểu chữ, trục và nền trong lúc vẽ hình."""
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,
            'axes.spines.top':False,'axes.spines.right':False,
            'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'}):
        yield


def save(fig, output, name):
    """Lưu hình ở ba định dạng PDF, SVG, PNG rồi đóng hình."""
    output=Path(output)
    for ext in ['pdf','svg','png']:
        path=output/(name+'.'+ext)
        if path.exists():raise FileExistsError(path)
        fig.savefig(path,dpi=300,facecolor='white',transparent=False)
    plt.close(fig)


def dataset_figures(data,output):
    """Vẽ phân bố mẫu và độ dài văn bản rồi trả về chú thích các hình."""
    with style():
        fig,axes=plt.subplots(2,2,figsize=(8,6.5),layout='constrained')
        for ax,field,title in zip(axes.flat,['book_code','topic','question_type','answer_type'],
                                  ['(a) Source books','(b) Source-book chapters','(c) Question types','(d) Answer types']):
            rows=[r for r in data['counts'] if r['field']==field]
            names=sorted({r['group'] for r in rows});x=np.arange(len(names));width=.24
            lookup={(r['split'],r['group']):r['n'] for r in rows}
            for i,split in enumerate(SPLITS):
                values=[lookup.get((split,name),0) for name in names]
                draw=ax.barh if field=='question_type' else ax.bar
                bars=draw(x+(i-1)*width,values,width,label=split.capitalize(),color=COLORS[i],
                          edgecolor='black',linewidth=.4,hatch=['','//','..'][i])
                ax.bar_label(bars,fontsize=6,padding=2)
            if field=='question_type':
                ax.set_yticks(x,[s.replace('_',' ') for s in names],fontsize=7)
                ax.set(xlabel='Number of QA pairs',title=title,xlim=(0,None))
                ax.margins(x=.18)
            else:
                ax.set_xticks(x,[s.replace('_','\n') for s in names],fontsize=7)
                ax.set(ylabel='Number of QA pairs',title=title,ylim=(0,None))
                ax.margins(y=.18)
        axes[0,0].legend(fontsize=8)
        save(fig,output,'D1_dataset_distribution')
        fig,ax=plt.subplots(figsize=(6.3,2.7),layout='constrained')
        x=np.arange(3);width=.24
        for i,field in enumerate(['qa','images','groups']):
            bars=ax.bar(x+(i-1)*width,[r[field] for r in data['splits']],width,
                color=COLORS[i],edgecolor='black',linewidth=.4,hatch=['','//','..'][i],label=field)
            ax.bar_label(bars,padding=3,fontsize=8)
        ax.set_xticks(x,[r['split'].capitalize() for r in data['splits']])
        ax.set(ylabel='Count',ylim=(0,None));ax.margins(y=.15);ax.legend()
        save(fig,output,'D1_split_units')
        fig,axes=plt.subplots(1,3,figsize=(8,2.8),layout='constrained')
        for ax,field in zip(axes,['question','answer','explanation']):
            for i,split in enumerate(SPLITS):
                values=sorted(r['length'] for r in data['lengths'] if r['split']==split and r['field']==field)
                ax.step([values[0]]+values,np.r_[0,np.arange(1,len(values)+1)/len(values)],where='post',
                    color=COLORS[i],linestyle=['-','--',':'][i],label=split.capitalize())
            ax.set(title=field.capitalize(),xlabel='Whitespace-delimited units',ylabel='Empirical CDF',ylim=(0,1),xlim=(0,None))
        axes[0].legend(fontsize=7)
        save(fig,output,'D2_text_lengths_ecdf')
    return '''# Chú thích hình dữ liệu

- D1_dataset_distribution: Số QA thực tế theo sách nguồn, chương nguồn, loại câu hỏi và loại đáp án trên ba split đã khóa. Mỗi cột có số đếm; trục cột bắt đầu từ 0. Chủ đề/chương lấy từ metadata học liệu, chưa phải thẩm định chủ đề riêng từng QA. Nguồn chi tiết ở counts.csv và manifest.json. Cách trình bày phân bố có tiền lệ trong ScienceQA Hình 2–4; không sao chép số liệu.
- D1_split_units: Số QA, ảnh và nhóm nguồn là ba đơn vị khác nhau, không cộng chúng thành tổng mẫu độc lập. Số liệu: splits.csv.
- D2_text_lengths_ecdf: ECDF độ dài hỏi/đáp/lời giải bằng số đơn vị phân cách bởi khoảng trắng sau NFC. Không gọi đây là số từ tiếng Việt hoặc token T5; không có smoothing. Mỗi split dùng toàn bộ QA của split. Số liệu từng QA: lengths.csv. ECDF được chọn để không phải điều chỉnh bin theo dữ liệu; các bài ScienceQA và OpenViVQA cung cấp tiền lệ phân tích độ dài, không phải yêu cầu phải dùng đúng loại đồ thị.

Các hình chỉ mô tả dữ liệu; không chứa kết quả mô hình hoặc khoảng tin cậy giả. PDF/SVG dạng vector, PNG 300 DPI; cần kiểm tra lại ở kích thước chèn Word thực tế.
'''


def result_figures(overall,groups,comparisons,histories,resources,output,phase_summary=None,costs=None):
    """Vẽ kết quả cho các cấu hình có dữ liệu và trả về chú thích tương ứng."""
    captions=['# Chú thích hình kết quả\n',
              'Chỉ dùng cấu hình có artifact được chỉ định. Cấu hình thiếu không được gán điểm 0. Các điểm tổng gồm mọi QA, kể cả lỗi.']
    with style():
        fig,axes=plt.subplots(1,2,figsize=(7,3),layout='constrained')
        for ax,fields,title in [(axes[0],['strict_em_pct','canonical_em_pct','token_f1_pct'],'Answer matching'),
                                (axes[1],['bleu4_explanation_pct','rougeL_explanation_pct'],'Explanation text overlap')]:
            for j,field in enumerate(fields):
                ax.plot([r['config'] for r in overall],[r[field] for r in overall],
                    marker=MARKERS[j],color=COLORS[j],linestyle='none',label=field.replace('_pct',''))
            ax.set(ylabel='Score (%)',ylim=(0,100),title=title);ax.legend(fontsize=7)
        save(fig,output,'R1_model_scores')
        captions.append('R1: Strict EM là chỉ số đáp án chính; điểm khớp chuỗi lời giải ở panel riêng không chứng minh đúng Vật lí. Đây là điểm trên một split và các điều kiện chung được ghi trong analysis.json; không phải trung bình nhiều seed. Số QA/lỗi ở overall.csv.')
        if comparisons:
            fig,ax=plt.subplots(figsize=(6.3,2.5),layout='constrained')
            for i,row in enumerate(comparisons):
                lo,hi=row['ci95_pp'];point=row['difference_pp']
                # Vẽ riêng hai đầu khoảng tin cậy vì khoảng phân vị có thể nằm lệch khỏi ước lượng điểm.
                ax.hlines(i,lo,hi,color=COLORS[i],linewidth=2)
                ax.plot([lo,hi],[i,i],'|',color=COLORS[i]);ax.plot(point,i,MARKERS[i],color=COLORS[i])
            ax.axvline(0,color='black',linestyle='--',linewidth=.8)
            ax.set_yticks(range(len(comparisons)),[r['comparison'] for r in comparisons])
            ax.set(xlabel='Strict EM difference (percentage points)',title='Paired cluster bootstrap: percentile 95% CI')
            save(fig,output,'R2_paired_differences')
            captions.append('R2: 2.000 lượt paired cluster bootstrap, seed 42, giữ mọi QA và multiplicity của nhóm được lấy lại. Chấm micro-average theo QA; CI phân vị 2,5–97,5%. Bất định theo nhóm kiểm tra, không phải biến thiên seed học. n và số nhóm ở comparisons.csv; mọi replicate ở bootstrap_replicates.csv. Không thêm p-value/dấu sao.')
        configs=[r['config'] for r in overall]
        for field in ['question_type','answer_type','book_code','topic']:
            rows=[r for r in groups if r['field']==field]
            names=sorted({r['group'] for r in rows});lookup={(r['config'],r['group']):r for r in rows}
            matrix=np.full((len(names),len(configs)),np.nan)
            for i,name in enumerate(names):
                for j,config in enumerate(configs):
                    if (config,name) in lookup:matrix[i,j]=lookup[config,name]['strict_em_pct']
            fig,ax=plt.subplots(figsize=(6.3,max(2.6,len(names)*.44)),layout='constrained')
            cmap=plt.get_cmap('Blues').with_extremes(bad='#dddddd')
            im=ax.imshow(np.ma.masked_invalid(matrix),cmap=cmap,vmin=0,vmax=100,aspect='auto')
            ax.set_xticks(range(len(configs)),configs);ax.set_yticks(range(len(names)),[n.replace('_',' ') for n in names])
            for i,name in enumerate(names):
                for j,config in enumerate(configs):
                    row=lookup.get((config,name))
                    ax.text(j,i, 'N/A' if row is None else f"{row['strict_em_pct']:.1f}\nn={row['n']}",
                            ha='center',va='center',fontsize=8,color='white' if row and row['strict_em_pct']>60 else 'black')
            fig.colorbar(im,ax=ax,label='Strict EM (%)');ax.set_title(field.replace('_',' ').capitalize())
            save(fig,output,'R3_'+field)
        captions.append('R3: Strict EM theo nhóm với n ngay trong mỗi ô, thang chung 0–100%. Nhóm vắng là N/A; các nhóm nhỏ chỉ mô tả, không tự kết luận khác biệt có ý nghĩa. Chapter/topic là metadata nguồn. Tiền lệ phân tích nhóm: OpenViVQA §6.1–6.2. Số liệu ở groups.csv.')
        for name,info in histories.items():
            rows=info['history'];run=info['run'];complete=info['complete']
            if not rows:continue
            fig,axes=plt.subplots(1,3,figsize=(8.5,2.8),layout='constrained')
            x=[r['optimizer_steps'] for r in rows]
            axes[0].plot(x,[r.get('train_token_loss',math.nan) for r in rows],'o-',color=COLORS[0])
            axes[1].plot(x,[r['validation_token_loss'] for r in rows],'s--',color=COLORS[1])
            axes[2].plot([0]+x,[complete['baseline_generation_score']*100]+[
                r['generation']['score']*100 if not r['generation'].get('runtime_failed_n',0) else math.nan for r in rows],'^-',color=COLORS[2])
            for r in rows:
                if not r.get('epoch_completed',False):
                    axes[2].plot(r['optimizer_steps'],r['generation']['score']*100,'o',
                        markerfacecolor='white',markeredgecolor='black',label='Partial epoch')
            for ax,title in zip(axes,['Train token-weighted loss','Validation token-weighted loss','Generated Validation score (%)']):
                ax.set(xlabel='Optimizer updates',title=title)
            axes[2].set_ylim(0,100)
            selected=complete['selected_epoch']
            point=next((r['optimizer_steps'] for r in rows if r['epoch']==selected),0)
            axes[2].axvline(point,color='black',linestyle=':',label=f'Selected epoch {selected}');axes[2].legend(fontsize=7)
            save(fig,output,'T1_'+name)
            captions.append(f"T1_{name}: điểm Validation theo bước, chọn epoch {selected}; metric: {run.get('selection_metric','unknown')}. Train/Validation loss ở panel riêng; train cũ không có token loss để trống. Epoch hoàn thành và số bước ở histories.json; không smoothing, không coi checkpoint là seed độc lập. Tiền lệ biểu diễn tiến trình: BLIP-2 Hình 5.")
        measured=[r for r in resources if r.get('comparable') and r['p50_ms'] is not None and r['p90_ms'] is not None]
        if measured:
            fig,ax=plt.subplots(figsize=(6.3,2.8),layout='constrained')
            for j,field in enumerate(['p50_ms','p90_ms']):
                ax.plot([r['config'] for r in measured],[r[field] for r in measured],
                    marker=MARKERS[j],linestyle='none',color=COLORS[j],label=field)
            ax.set(ylabel='Measured pipeline latency (ms)',ylim=(0,None));ax.legend()
            save(fig,output,'C1_latency_quantiles')
            captions.append('C1: P50/P90 của ca thành công có phép đo; số lỗi và ca thiếu phép đo ở resources.csv. Đây là phân vị quan sát, không phải CI. So sánh phải cùng GPU, warm-up và phạm vi online/prepared-input. Tiền lệ báo chất lượng cùng thời gian: mPLUG Hình 3–4.')
        if phase_summary:
            available=[r for r in phase_summary if r['peak_allocated_mb'] is not None]
            if available:
                fig,ax=plt.subplots(figsize=(7,max(3,len(available)*.28)),layout='constrained')
                labels=[r['config']+' / '+r['origin']+' / '+r['phase'].replace('_',' ') for r in available]
                ax.barh(labels,[r['peak_allocated_mb'] for r in available],color=COLORS[0],edgecolor='black',linewidth=.4)
                ax.set(xlabel='Peak PyTorch allocated memory (MiB)',xlim=(0,None))
                save(fig,output,'C2_phase_memory')
                captions.append('C2: VRAM PyTorch allocated đỉnh từng pha, gồm các mô hình đang thường trú; không phải toàn bộ bộ nhớ thiết bị. Thiếu phép đo không được ghi 0. Số liệu và thời gian tiêu thụ từng pha, gồm attempt thất bại/rollback, ở phase_summary.csv; checkpoint I/O nằm trong pha học nên không cộng chồng các pha. Chi phí giai đoạn ScienceQA S1 phải báo thêm khi diễn giải tổng chi phí S2; không chỉ lấy pha EduVQA.')
        measured_costs=[r for r in costs or [] if r['total_training_attempt_wall_ms'] is not None]
        if measured_costs:
            fig,ax=plt.subplots(figsize=(6.3,2.8),layout='constrained')
            ax.bar([r['config'] for r in measured_costs],[r['total_training_attempt_wall_ms']/3600000 for r in measured_costs],
                   color=COLORS[0],edgecolor='black',linewidth=.4)
            ax.set(ylabel='Consumed training-attempt wall time (hours)',ylim=(0,None))
            save(fig,output,'C3_training_cost')
            captions.append('C3: Tổng wall time thực đo các attempt, gồm chuẩn bị trong runner, nạp mô hình, Validation, checkpoint và phục hồi; không phải GPU kernel time hay tiền thuê cả instance. S2 gồm cả S1 và giai đoạn EduVQA; thiếu một giai đoạn thì không vẽ tổng. S0 là N/A. training_costs.csv ghi phạm vi; môi trường từng lượt ở histories.json, khác GPU không được diễn giải như lợi thế thuật toán về tốc độ.')
    return '\n\n'.join(captions)+'\n'
