import cv2
import numpy as np
from skimage import morphology, filters, measure
from skimage.morphology import disk
import matplotlib.pyplot as plt
import os


class DetectorAutodromo:
    def __init__(self, caminho_imagem):
        self.caminho_imagem = caminho_imagem
        self.original = None
        self.cinza = None
        self.etapas = {}
        self.descricoes = {}
        
    def carregar_imagem(self):
        if not os.path.isabs(self.caminho_imagem):
            self.caminho_imagem = os.path.abspath(self.caminho_imagem)
        
        if not os.path.exists(self.caminho_imagem):
            raise ValueError(f"Arquivo nao encontrado: {self.caminho_imagem}")
        
        self.original = cv2.imdecode(np.fromfile(self.caminho_imagem, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.original is None:
            raise ValueError(f"Nao foi possivel carregar a imagem: {self.caminho_imagem}")
        self.cinza = self.original
        
        self.etapas['original'] = self.cinza
        self.descricoes['original'] = "Imagem original"
        return self.cinza
    
    def etapa1_filtro_gaussiano(self, tamanho_kernel=5, sigma=1.0):
        imagem = self.cinza.copy()
        imagem_gaussiana = cv2.GaussianBlur(imagem, (tamanho_kernel, tamanho_kernel), sigma)
        
        self.etapas['01_gaussiano'] = imagem_gaussiana
        self.descricoes['01_gaussiano'] = f"Etapa 1: Filtro Gaussiano (kernel={tamanho_kernel}, sigma={sigma})"
        
        return imagem_gaussiana
    
    def etapa2_remover_sombreamento(self, imagem_gaussiana):
        elemento_grande = disk(15)
        fundo = cv2.morphologyEx(imagem_gaussiana, cv2.MORPH_CLOSE, elemento_grande)
        imagem_corrigida = cv2.divide(imagem_gaussiana.astype(np.float32), fundo.astype(np.float32) + 1e-6)
        imagem_corrigida = (imagem_corrigida * 255).astype(np.uint8)
        
        self.etapas['02_sem_sombra'] = imagem_corrigida
        self.descricoes['02_sem_sombra'] = "Etapa 2: Remocao de sombreamento"
        
        return imagem_corrigida
    
    def etapa3_realce_contraste(self, imagem_corrigida):
        elemento_disco = disk(7)
        
        abertura = cv2.morphologyEx(imagem_corrigida, cv2.MORPH_OPEN, elemento_disco)
        top_hat_abertura = cv2.subtract(imagem_corrigida, abertura)
        
        fechamento = cv2.morphologyEx(imagem_corrigida, cv2.MORPH_CLOSE, elemento_disco)
        top_hat_fechamento = cv2.subtract(fechamento, imagem_corrigida)
        
        imagem_realcada = cv2.add(imagem_corrigida, top_hat_abertura)
        imagem_realcada = cv2.subtract(imagem_realcada, top_hat_fechamento)
        
        self.etapas['03_contraste_realcado'] = imagem_realcada
        self.descricoes['03_contraste_realcado'] = "Etapa 3: Realce de contraste (Top-Hat por Abertura e Fechamento)"
        
        return imagem_realcada
    
    def etapa4_binarizacao(self, imagem):
        _, binaria = cv2.threshold(imagem, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        self.etapas['04_binaria'] = binaria
        self.descricoes['04_binaria'] = "Etapa 4: Binarizacao (Threshold de Otsu)"
        
        return binaria
    
    def etapa5_limpeza_morfologica(self, binaria, tamanho_abrir=3, tamanho_fechar=5):
        elemento_abrir = disk(tamanho_abrir)
        elemento_fechar = disk(tamanho_fechar)
        
        imagem_aberta = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, elemento_abrir)
        
        imagem_fechada = cv2.morphologyEx(imagem_aberta, cv2.MORPH_CLOSE, elemento_fechar)
        
        self.etapas['05_limpa'] = imagem_fechada
        self.descricoes['05_limpa'] = f"Etapa 5: Limpeza morfologica (Abertura r={tamanho_abrir}, Fechamento r={tamanho_fechar})"
        
        return imagem_fechada
    
    def detectar_bordas_opcional(self, imagem, usar_canny=True, limiar_baixo=50, limiar_alto=150):
        sobel_x = cv2.Sobel(imagem, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(imagem, cv2.CV_64F, 0, 1, ksize=3)
        magnitude_sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        magnitude_sobel = np.uint8(np.clip(magnitude_sobel, 0, 255))
        
        self.etapas['sobel'] = magnitude_sobel
        self.descricoes['sobel'] = "Detector de bordas Sobel"
        
        bordas_canny = None
        if usar_canny:
            bordas_canny = cv2.Canny(imagem, limiar_baixo, limiar_alto)
            self.etapas['canny'] = bordas_canny
            self.descricoes['canny'] = f"Detector Canny ({limiar_baixo}/{limiar_alto})"
        
        elemento = disk(2)
        imagem_dilatada = cv2.dilate(imagem, elemento)
        imagem_erodida = cv2.erode(imagem, elemento)
        gradiente_morf = cv2.subtract(imagem_dilatada, imagem_erodida)
        
        self.etapas['gradiente_morf'] = gradiente_morf
        self.descricoes['gradiente_morf'] = "Gradiente morfologico"
        
        return bordas_canny, gradiente_morf
    
    def salvar_etapa_imagem(self, nome_etapa, pasta_saida="output_trabalho_02"):
        os.makedirs(pasta_saida, exist_ok=True)
        
        if nome_etapa in self.etapas:
            imagem = self.etapas[nome_etapa]
            descricao = self.descricoes[nome_etapa]
            
            plt.figure(figsize=(10, 8))
            if len(imagem.shape) == 3:
                plt.imshow(imagem)
            else:
                plt.imshow(imagem, cmap='gray')
            
            plt.title(descricao, fontsize=14, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(f"{pasta_saida}/{nome_etapa}.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            cv2.imwrite(f"{pasta_saida}/{nome_etapa}.png", imagem)
            print(f"  -> Salva: {nome_etapa}.png - {descricao}")
    
    
    def salvar_resumo_5_etapas(self, pasta_saida="output_trabalho_02"):
        os.makedirs(pasta_saida, exist_ok=True)
        
        etapas_principais = ['01_gaussiano', '02_sem_sombra', '03_contraste_realcado', 
                             '04_binaria', '05_limpa']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        axes[0].imshow(self.cinza, cmap='gray')
        axes[0].set_title('Imagem Original', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        for idx, etapa in enumerate(etapas_principais):
            if etapa in self.etapas:
                imagem = self.etapas[etapa]
                descricao = self.descricoes[etapa]
                
                axes[idx + 1].imshow(imagem, cmap='gray')
                axes[idx + 1].set_title(descricao, fontsize=10, fontweight='bold')
                axes[idx + 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{pasta_saida}/resumo_5_etapas.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n  -> Salvo resumo: resumo_5_etapas.png")
    
    
    def executar(self, pasta_saida="output_trabalho_02"):
        print("\n=== DETECÇÃO DE AUTÓDROMO - 5 ETAPAS ===")
        print(f"Pasta de saída: {pasta_saida}\n")
        
        self.carregar_imagem()
        print("Etapa 0: Imagem original carregada\n")
        
        print("Etapa 1: Aplicando Filtro Gaussiano...")
        imagem_gaussiana = self.etapa1_filtro_gaussiano(tamanho_kernel=5, sigma=1.0)
        self.salvar_etapa_imagem('01_gaussiano', pasta_saida)
        
        print("\nEtapa 2: Removendo sombreamento...")
        imagem_sem_sombra = self.etapa2_remover_sombreamento(imagem_gaussiana)
        self.salvar_etapa_imagem('02_sem_sombra', pasta_saida)
        
        print("\nEtapa 3: Realçando contraste (Top-Hat)...")
        imagem_realcada = self.etapa3_realce_contraste(imagem_sem_sombra)
        self.salvar_etapa_imagem('03_contraste_realcado', pasta_saida)
        
        print("\nEtapa 4: Binarizando imagem...")
        imagem_binaria = self.etapa4_binarizacao(imagem_realcada)
        self.salvar_etapa_imagem('04_binaria', pasta_saida)
        
        print("\nEtapa 5: Limpeza morfológica (Abertura + Fechamento)...")
        imagem_final = self.etapa5_limpeza_morfologica(imagem_binaria, tamanho_abrir=3, tamanho_fechar=5)
        self.salvar_etapa_imagem('05_limpa', pasta_saida)
        
        self.salvar_resumo_5_etapas(pasta_saida)
        
        print("\n=== PROCESSAMENTO CONCLUÍDO ===")
        print(f"Verifique as imagens em: {pasta_saida}/")
        
        return imagem_final


def main():
    caminho_imagem = "Autódromo.jpg"
    detector = DetectorAutodromo(caminho_imagem)
    resultado = detector.executar(pasta_saida="output_trabalho_02")


if __name__ == "__main__":
    main()
