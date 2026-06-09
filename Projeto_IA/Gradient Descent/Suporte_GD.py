import cv2
import numpy as np


def desenhar(event, x, y, flags, param):

    global x_antigo, y_antigo, desenhando
    if event == cv2.EVENT_LBUTTONDOWN:
        desenhando = True
        x_antigo, y_antigo =  x,y
    elif event == cv2.EVENT_MOUSEMOVE:
        
        if desenhando:
            cv2.line(img, (x_antigo, y_antigo), (x,y), 255, 10)
            #cv2.circle(img, (x, y), 10, 255, -1, cv2.LINE_AA) # Desenha um círculo branco
            #cv2.circle(img, (x, y), 3, 240, -1, cv2.LINE_AA)
            x_antigo, y_antigo =  x,y
    elif event == cv2.EVENT_LBUTTONUP:
        desenhando = False



def desenho():
    global img, desenhando
    desenhando = False
    img = np.zeros((280, 280), dtype="uint8")
    
    x_antigo, y_antigo =  -1,-1
    cv2.namedWindow("Desenhe o numero")
    cv2.setMouseCallback("Desenhe o numero", desenhar)
    while True:
        cv2.imshow("Desenhe o numero", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"): # Aperte Q para sair e processar
            break
        if key == ord("c"): # Aperte C para limpar a tela
            img[:] = 0

    img = cv2.resize(img, (28,28))
#cv2.imshow('iamge',img)
#cv2.waitKey(0)
    n, m = img.shape
    transf = np.zeros(n*m)
    x = 0
    for i in range(len(img)):
        for j in range(len(img[i])):
            transf[x] = img[i][j]
            x +=1
    return transf


#cv2.destroyAllWindows()