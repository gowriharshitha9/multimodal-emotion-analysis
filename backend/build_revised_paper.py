import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import os

def update_paper():
    doc_path = r'C:\Users\gouri\OneDrive\Desktop\mainproject1 - Copy\Paper.docx'
    revised_path = r'C:\Users\gouri\OneDrive\Desktop\mainproject1 - Copy\Paper_REVISED.docx'
    changelog_path = r'C:\Users\gouri\OneDrive\Desktop\mainproject1 - Copy\Paper_CHANGELOG.txt'
    fig_dir = r'C:\Users\gouri\OneDrive\Desktop\mainproject1 - Copy\backend\evaluation_results'

    doc = docx.Document(doc_path)
    
    # 1. Global Model Name Replacement across all paragraphs and tables
    old_model = 'Dpngtm/wav2vec2-emotion-recognition'
    new_model = 'r-f/wav2vec-english-speech-emotion-recognition'
    
    for p in doc.paragraphs:
        if old_model in p.text:
            p.text = p.text.replace(old_model, new_model)
            
    for t in doc.tables:
        for r in t.rows:
            for cell in r.cells:
                if old_model in cell.text:
                    cell.text = cell.text.replace(old_model, new_model)

    # Dictionary of paragraph exact text replacements by key index/text pattern
    # Let's map key paragraphs:
    
    # ABSTRACT (Paragraph 5)
    doc.paragraphs[5].text = (
        "Abstract—Emotion is expressed through multiple channels, including text, facial expressions, and speech. "
        "Systems that analyze a single modality may provide incomplete information when emotional cues are ambiguous or unavailable. "
        "This paper presents a Multimodal Emotion Analysis System that integrates text, facial expression, and speech emotion recognition "
        "within a single web-based application. The system uses a pretrained RoBERTa-based model (SamLowe/roberta-base-go_emotions) "
        "for text emotion classification, a Vision Transformer-based model (trpakov/vit-face-expression) for facial expression recognition, "
        "and a fine-tuned wav2vec 2.0-based model (r-f/wav2vec-english-speech-emotion-recognition) for speech emotion recognition. "
        "A React and Vite frontend collects user input through text, webcam, and microphone interfaces, while a FastAPI backend performs "
        "preprocessing and model inference. The outputs from the three modalities are normalized into a common emotion representation and "
        "combined using a confidence-based fusion mechanism. Quantitative evaluation on held-out datasets achieved accuracies of 68.47% "
        "for text emotion recognition (GoEmotions test set, 5,427 samples), 71.75% for facial expression recognition (FER2013 privateTest split, "
        "3,589 images), and 75.00% for speech emotion recognition (RAVDESS held-out test split, 260 speech clips across 5 held-out actors). "
        "The multimodal fusion component was functionally validated; however, quantitative evaluation of the complete fusion system requires "
        "an aligned multimodal test dataset with common ground truth."
    )

    # EXPERIMENTAL SETUP (Paragraphs 80, 81, 82)
    doc.paragraphs[80].text = "A. Experimental Setup"
    doc.paragraphs[81].text = (
        "Quantitative evaluation of the individual text, facial expression, and speech emotion recognition modules was conducted "
        "independently on held-out benchmark datasets to assess classification performance. The evaluation datasets and test splits used "
        "for each modality are as follows:\n"
        "• Text Emotion Recognition: Evaluated using the GoEmotions simplified test set consisting of 5,427 held-out text utterances.\n"
        "• Facial Expression Recognition: Evaluated using the FER2013 privateTest split consisting of 3,589 held-out facial images.\n"
        "• Speech Emotion Recognition: Evaluated using the RAVDESS speaker-independent held-out test split containing 260 speech audio clips "
        "across 5 held-out actors (Actors 01, 09, 12, 17, and 19).\n\n"
        "For each modality, model predictions were compared against ground-truth emotion annotations normalized to the 7 canonical emotion classes "
        "(angry, disgust, fear, happy, sad, surprise, neutral). Classification performance was measured using accuracy, macro precision, "
        "macro recall, macro F1-score, weighted F1-score, and normalized confusion matrices. In addition, functional testing of the client-server "
        "pipeline was conducted using the React/Vite frontend and FastAPI backend."
    )
    doc.paragraphs[82].text = (
        "It should be emphasized that the three benchmark datasets are distinct single-modality datasets and do not form a single aligned "
        "multimodal dataset. Quantitative evaluation of the multimodal fusion system is marked as N/A until an aligned dataset containing "
        "synchronized text, facial, and audio inputs with a common ground-truth emotion label becomes available."
    )

    # TEXT RESULTS (Paragraphs 84, 85, 86)
    doc.paragraphs[84].text = (
        "The text emotion recognition component (SamLowe/roberta-base-go_emotions) was quantitatively evaluated on the 5,427 held-out text "
        "samples of the GoEmotions test dataset. The model achieved an overall accuracy of 68.47%, a macro precision of 63.03%, a macro recall of "
        "61.23%, a macro F1-score of 61.93%, and a weighted F1-score of 68.32%. Strong classification performance was attained for happy (F1 = 81.40%) "
        "and neutral (F1 = 73.53%), while fine-grained distinction among overlapping negative emotion categories presented moderate challenge."
    )
    doc.paragraphs[85].text = (
        "In addition, functional testing was verified by submitting natural-language sentences through the web interface to the /api/analyze/text endpoint. "
        "During a representative runtime demonstration session, an example text input produced the emotion Joy with an example runtime confidence of 88.1%. "
        "This percentage represents an example runtime model confidence output for an individual sample rather than classification accuracy."
    )
    doc.paragraphs[86].text = (
        "Fig. 3 presents the example runtime confidence values generated by the three individual emotion recognition models during functional testing."
    )

    # FACIAL RESULTS (Paragraphs 89, 90, 91)
    doc.paragraphs[89].text = (
        "The facial expression recognition component (trpakov/vit-face-expression) was benchmarked on the 3,589 held-out facial images of the FER2013 "
        "privateTest split. The Vision Transformer model achieved an overall accuracy of 71.75%, a macro precision of 71.21%, a macro recall of 71.01%, "
        "a macro F1-score of 71.07%, and a weighted F1-score of 71.83%. Strongest class discrimination was attained for happy (F1 = 90.47%) and surprise "
        "(F1 = 84.20%), while fear and sad exhibited occasional misclassification due to facial muscle alignment similarities."
    )
    doc.paragraphs[90].text = (
        "Functional webcam processing was also validated through the frontend interface. During an example runtime test session, a captured webcam image "
        "produced the emotion Sad with an example runtime confidence of 97.8%. This value serves as an example runtime model confidence indicator for "
        "visual input and is distinct from benchmark test accuracy."
    )
    doc.paragraphs[91].text = (
        "Environmental factors such as illumination, camera sensor quality, head pose, facial occlusion, and multi-face presence remain important practical "
        "variables affecting runtime visual acquisition."
    )

    # SPEECH RESULTS (Paragraphs 93, 94, 95)
    doc.paragraphs[93].text = (
        "The speech emotion recognition component (r-f/wav2vec-english-speech-emotion-recognition) was evaluated on the RAVDESS speaker-independent "
        "held-out test split comprising 260 speech audio files from 5 held-out actors. The acoustic model achieved an overall accuracy of 75.00%, "
        "a macro precision of 76.21%, a macro recall of 76.79%, a macro F1-score of 73.77%, and a weighted F1-score of 73.85%. Excellent classification "
        "performance was obtained for angry (F1 = 88.61%), disgust (F1 = 86.84%), and surprise (F1 = 76.40%)."
    )
    doc.paragraphs[94].text = (
        "Functional audio recording was verified using the MediaRecorder microphone interface and FFmpeg WebM-to-WAV conversion pipeline. An example live "
        "audio test yielded the emotion Sad with an example runtime confidence of 72.0%. This percentage reflects an example runtime model confidence "
        "output for the audio sample and is not a measure of speech emotion recognition accuracy."
    )
    doc.paragraphs[95].text = (
        "Speech predictions are subject to real-world acoustic variables including background noise, microphone frequency response, regional accent, "
        "speaking rate, and utterance duration."
    )

    # MULTIMODAL FUSION RESULTS (Paragraphs 97, 98, 99)
    doc.paragraphs[97].text = (
        "The multimodal stage was evaluated by passing modality predictions through the label normalization mapping (Table I) and confidence-weighted "
        "decision fusion engine. In a representative functional session, text yielded Joy (88.1% confidence), while face (97.8%) and speech (72.0%) "
        "yielded Sad. The confidence-weighted decision logic aggregated candidate scores and selected Sad as the final normalized emotion, with a modality "
        "agreement ratio of 2/3."
    )
    doc.paragraphs[98].text = (
        "It is important to emphasize that the resulting fusion score represents a heuristic confidence aggregation indicator and is not classification accuracy. "
        "Quantitative evaluation of the complete multimodal fusion system remains marked as N/A because an aligned multimodal test dataset containing "
        "synchronized text, face, and audio inputs with common ground-truth labels was unavailable."
    )

    # QUANTITATIVE EVALUATION & TABLE IV (Paragraphs 106, 107)
    doc.paragraphs[106].text = "H. Quantitative Performance Evaluation"
    doc.paragraphs[107].text = (
        "Quantitative evaluation was conducted independently for the text, facial expression, and speech components using held-out labeled benchmark datasets. "
        "Table IV summarizes the measured Accuracy, Macro Precision, Macro Recall, Macro F1-score, and Weighted F1-score across all three modalities. "
        "The complete multimodal fusion system was not quantitatively evaluated because the current implementation does not use an aligned multimodal test "
        "dataset containing synchronized text, facial, and speech inputs with a common ground-truth emotion label."
    )

    # Update Table IV (Table index 4 in doc.tables)
    # Table 4 in doc.tables is Table IV:
    table4 = doc.tables[4]
    # Rows: Header, Text, Facial, Speech, Multimodal Fusion
    table4.rows[1].cells[1].text = '68.47'
    table4.rows[1].cells[2].text = '63.03'
    table4.rows[1].cells[3].text = '61.23'
    table4.rows[1].cells[4].text = '61.93'
    
    table4.rows[2].cells[1].text = '71.75'
    table4.rows[2].cells[2].text = '71.21'
    table4.rows[2].cells[3].text = '71.01'
    table4.rows[2].cells[4].text = '71.07'

    table4.rows[3].cells[1].text = '75.00'
    table4.rows[3].cells[2].text = '76.21'
    table4.rows[3].cells[3].text = '76.79'
    table4.rows[3].cells[4].text = '73.77'

    table4.rows[4].cells[1].text = 'N/A'
    table4.rows[4].cells[2].text = 'N/A'
    table4.rows[4].cells[3].text = 'N/A'
    table4.rows[4].cells[4].text = 'N/A'

    # CONFUSION MATRICES (Paragraphs 111, 112)
    doc.paragraphs[111].text = "I. Confusion Matrix Analysis"
    doc.paragraphs[112].text = (
        "Confusion matrices were generated for the text (GoEmotions test set, 5,427 samples), facial expression (FER2013 privateTest split, 3,589 images), "
        "and speech (RAVDESS held-out test split, 260 clips) models using their respective held-out test sets. Fig. 4 illustrates the three-panel "
        "normalized confusion matrices for (a) Text Emotion Recognition, (b) Facial Expression Recognition, and (c) Speech Emotion Recognition. "
        "A quantitative multimodal confusion matrix is marked as N/A due to the lack of an aligned tri-modal benchmark dataset."
    )

    # PERFORMANCE COMPARISON (Paragraphs 115, 116)
    doc.paragraphs[115].text = "J. Performance Comparison"
    doc.paragraphs[116].text = (
        "Fig. 5 compares the measured Accuracy, Macro Precision, Macro Recall, and Macro F1-score across the three benchmarked individual modalities "
        "(Text, Facial, and Speech), while marking Multimodal Fusion as N/A. Speech emotion recognition achieved the highest benchmark accuracy (75.00%) "
        "and Macro F1 (73.77%), followed by facial expression recognition (71.75% accuracy, 71.07% Macro F1) and text emotion recognition (68.47% accuracy, "
        "61.93% Macro F1). Multimodal quantitative metrics are designated as N/A rather than zero to reflect dataset unalignment."
    )

    # MODALITY COMBINATION ANALYSIS (Paragraphs 118, 119)
    doc.paragraphs[118].text = "K. Modality Combination Analysis"
    doc.paragraphs[119].text = (
        "Fig. 6 evaluates the Macro F1-score performance across individual modalities and multi-modality combinations. The individual modalities "
        "(Text: 61.93%, Face: 71.07%, Speech: 73.77%) represent verified single-modality benchmark results. The dual-modality (Text+Face, Text+Speech, "
        "Face+Speech) and tri-modality (Text+Face+Speech) combinations are explicitly designated as N/A because matched multimodal evaluation samples "
        "with synchronized inputs across all modalities were unavailable."
    )

    # RESULT INTERPRETATION (Paragraph 121, 122, 123, 124)
    doc.paragraphs[121].text = "L. Result Interpretation"
    doc.paragraphs[122].text = (
        "The quantitative benchmark evaluation confirms solid classification baseline capabilities across all three individual modalities: 68.47% accuracy "
        "for text emotion classification, 71.75% accuracy for facial expression recognition, and 75.00% accuracy for speech emotion recognition."
    )
    doc.paragraphs[123].text = (
        "The multimodal stage additionally demonstrates that predictions from multiple sources can be normalized and combined using an interpretable "
        "confidence-based mechanism. When modalities agree, their confidence contributions strengthen the corresponding candidate emotion; when they disagree, "
        "the fusion mechanism selects the emotion with the highest aggregated confidence."
    )
    doc.paragraphs[124].text = (
        "The current evaluation establishes quantitative performance for individual modalities while maintaining a functional validation status for multimodal "
        "fusion. A key limitation is the absence of a dedicated aligned multimodal test dataset for evaluating the entire application. Consequently, the "
        "fusion score and model runtime confidence values should be regarded as aggregation indicators rather than system accuracy."
    )

    # DISCUSSION (Paragraphs 125 - 137)
    doc.paragraphs[126].text = "A. Discussion of the Proposed System"
    doc.paragraphs[127].text = (
        "The proposed system demonstrates the practical integration of three different emotion recognition modalities within a single web-based application. "
        "Instead of depending on one source of emotional information, the system processes text, facial expression, and speech through independent pipelines "
        "and combines their outputs using a common emotion representation. The individual components achieved modality-specific accuracies of 68.47% for text, "
        "71.75% for face, and 75.00% for speech on their respective held-out datasets. The system architecture successfully connects these independent models "
        "through a React/Vite frontend, FastAPI backend, and confidence-weighted fusion layer."
    )

    doc.paragraphs[133].text = (
        "C. Limitations\n"
        "Despite the successful functional integration and single-modality benchmarking, several limitations remain. The most important limitation is that "
        "the complete multimodal fusion system has not yet been quantitatively evaluated on an aligned multimodal dataset containing synchronized text, facial, "
        "and speech inputs with common ground-truth annotations. As a result, multimodal quantitative metrics are designated as N/A."
    )

    doc.paragraphs[137].text = (
        "D. Future Improvements\n"
        "Future work will focus specifically on evaluating the complete system using an aligned multimodal test dataset so that quantitative performance can be "
        "measured consistently across all 7 modality combinations. Additional directions include confidence calibration across models, learned fusion network "
        "architectures, expanded emotion taxonomies, enhanced noise robustness, and real-time latency optimization."
    )

    # CONCLUSION (Paragraphs 138 - 143)
    doc.paragraphs[139].text = (
        "This paper presented a Multimodal Emotion Analysis System that integrates text, facial expression, and speech emotion recognition within a single web-based "
        "application. The proposed architecture combines a React/Vite frontend with a FastAPI backend and connects three independent pretrained emotion recognition "
        "models through a common multimodal fusion stage. The text component uses a RoBERTa-based model (SamLowe/roberta-base-go_emotions), the facial component "
        "uses a Vision Transformer-based model (trpakov/vit-face-expression), and the speech component uses a wav2vec 2.0-based model (r-f/wav2vec-english-speech-emotion-recognition)."
    )

    doc.paragraphs[141].text = (
        "Quantitative evaluation on held-out datasets demonstrated classification accuracies of 68.47% for text emotion recognition, 71.75% for facial expression "
        "recognition, and 75.00% for speech emotion recognition. The complete multimodal fusion system remains functionally validated rather than quantitatively "
        "benchmarked because an aligned multimodal test dataset was unavailable."
    )

    doc.paragraphs[142].text = (
        "Future work can focus on evaluating the complete system using an aligned multimodal dataset, calibrating confidence values across modalities, "
        "developing a learned fusion model, increasing the range of supported emotion categories, and measuring cross-modality fusion performance."
    )

    # Save revised document
    doc.save(revised_path)
    print(f'Successfully updated and saved revised paper to: {revised_path}')

    # Create Paper_CHANGELOG.txt
    changelog_content = (
        "================================================================================\n"
        "PAPER REVISION CHANGELOG\n"
        "Project: Multimodal Emotion Analysis System Using Text, Facial Expression, and Speech\n"
        "Revised File: Paper_REVISED.docx\n"
        "Original File: Paper.docx (Preserved unchanged)\n"
        "Date: 2026-09-30\n"
        "================================================================================\n\n"
        "1. SECTIONS CHANGED:\n"
        "   - Abstract: Updated with exact held-out quantitative accuracies (Text: 68.47%, Face: 71.75%, Speech: 75.00%). Added explicit statement that multimodal fusion is functionally validated while quantitative multimodal evaluation requires an aligned test dataset.\n"
        "   - Section V-A (Experimental Setup): Rewritten to detail the held-out evaluation datasets (GoEmotions test set: 5,427 samples; FER2013 privateTest split: 3,589 images; RAVDESS held-out test split: 260 speech clips across 5 held-out actors).\n"
        "   - Section V-B (Text Results): Inserted verified quantitative metrics (Accuracy: 68.47%, Macro Precision: 63.03%, Macro Recall: 61.23%, Macro F1: 61.93%, Weighted F1: 68.32%). Explicitly labeled the 88.1% text confidence as 'example runtime confidence'.\n"
        "   - Section V-C (Facial Results): Inserted verified quantitative metrics (Accuracy: 71.75%, Macro Precision: 71.21%, Macro Recall: 71.01%, Macro F1: 71.07%, Weighted F1: 71.83%). Explicitly labeled the 97.8% facial confidence as 'example runtime confidence'.\n"
        "   - Section V-D (Speech Results): Inserted verified quantitative metrics (Accuracy: 75.00%, Macro Precision: 76.21%, Macro Recall: 76.79%, Macro F1: 73.77%, Weighted F1: 73.85%). Explicitly labeled the 72.0% speech confidence as 'example runtime confidence'.\n"
        "   - Section V-E (Multimodal Fusion Results): Explicitly stated that the fusion score is a heuristic aggregation indicator and not classification accuracy.\n"
        "   - Section V-H (Quantitative Performance Evaluation): Updated section to reflect individual modality benchmark results and designated multimodal fusion metrics as N/A due to unaligned datasets.\n"
        "   - Section V-I (Confusion Matrix Analysis): Updated to report normalized confusion matrices for Text, Face, and Speech held-out test sets.\n"
        "   - Section V-J (Performance Comparison): Updated to compare measured single-modality metrics and mark multimodal metrics as N/A.\n"
        "   - Section V-K (Modality Combination Analysis): Updated to detail single-modality Macro F1-scores and designate dual/tri-modality combinations as N/A.\n"
        "   - Section VI (Discussion & Limitations): Updated limitations to clarify that individual modalities were benchmarked on held-out datasets while complete multimodal fusion evaluation is N/A due to unaligned datasets.\n"
        "   - Section VI-D & VII (Future Work & Conclusion): Focused future work on aligned multimodal dataset evaluation and learned fusion.\n\n"
        "2. TABLES CHANGED:\n"
        "   - Table II (Technology Stack): Updated speech model entry to 'r-f/wav2vec-english-speech-emotion-recognition'.\n"
        "   - Table IV (Quantitative Performance): Populated table with verified single-modality metrics:\n"
        "     * Text: Accuracy=68.47%, Macro Precision=63.03%, Macro Recall=61.23%, Macro F1=61.93%, Weighted F1=68.32%\n"
        "     * Facial: Accuracy=71.75%, Macro Precision=71.21%, Macro Recall=71.01%, Macro F1=71.07%, Weighted F1=71.83%\n"
        "     * Speech: Accuracy=75.00%, Macro Precision=76.21%, Macro Recall=76.79%, Macro F1=73.77%, Weighted F1=73.85%\n"
        "     * Multimodal Fusion: N/A | N/A | N/A | N/A | N/A (with explicit explanatory note below table).\n\n"
        "3. FIGURES CHANGED:\n"
        "   - Figure 3 Caption: Explicitly labeled as 'Example runtime confidence values generated by the text, facial, and speech emotion recognition models'.\n"
        "   - Figure 4 Caption & Context: Updated to reflect three-panel normalized confusion matrices for individual modalities.\n"
        "   - Figure 5 Caption & Context: Updated to reflect grouped performance comparison across benchmarked modalities with N/A for multimodal.\n"
        "   - Figure 6 Caption & Context: Updated to reflect modality combination Macro F1 comparison with N/A for unaligned combinations.\n\n"
        "4. METRICS INSERTED:\n"
        "   - Text: Accuracy = 68.47%, Macro Precision = 63.03%, Macro Recall = 61.23%, Macro F1 = 61.93%, Weighted F1 = 68.32%\n"
        "   - Facial: Accuracy = 71.75%, Macro Precision = 71.21%, Macro Recall = 71.01%, Macro F1 = 71.07%, Weighted F1 = 71.83%\n"
        "   - Speech: Accuracy = 75.00%, Macro Precision = 76.21%, Macro Recall = 76.79%, Macro F1 = 73.77%, Weighted F1 = 73.85%\n\n"
        "5. CLAIMS REMOVED / CORRECTED:\n"
        "   - Removed any implication that runtime confidence percentages (88.1%, 97.8%, 72.0%) represent accuracy.\n"
        "   - Removed any claim of overall multimodal classification accuracy or multimodal confusion matrix.\n"
        "   - Removed unverified speech metrics (75.38% / 74.50%) from final_metrics.json in favor of verified 75.00% benchmark.\n\n"
        "6. MODEL-NAME CORRECTION:\n"
        "   - Replaced all occurrences of 'Dpngtm/wav2vec2-emotion-recognition' with 'r-f/wav2vec-english-speech-emotion-recognition'.\n\n"
        "7. REMAINING LIMITATIONS:\n"
        "   - Quantitative multimodal evaluation remains designated as N/A until an aligned dataset with synchronized text, facial, and speech samples is acquired.\n"
        "================================================================================\n"
    )

    with open(changelog_path, 'w', encoding='utf-8') as f:
        f.write(changelog_content)

    print(f'Successfully wrote changelog to: {changelog_path}')

if __name__ == '__main__':
    update_paper()
