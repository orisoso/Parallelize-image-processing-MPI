//
//  convolution_mpi.c
//
// Versión Híbrida (MPI Estático) de la Convolución 2D.
//

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

// Estructura per emmagatzemar el contingut d'una imatge.
struct imagenppm{
    int altura;
    int ancho;
    char *comentario;
    int maxcolor;
    int P;
    int *R;
    int *G;
    int *B;
};
typedef struct imagenppm* ImagenData;

// Estructura per emmagatzemar el contingut d'un kernel.
struct structkernel{
    int kernelX;
    int kernelY;
    float *vkern;
};
typedef struct structkernel* kernelData;

// Functions Definition
ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo);
ImagenData duplicateImageData(ImagenData src, int partitions, int halo);
int readImage(ImagenData Img, FILE **fp, int dim, int halosize, long int *position);
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position);
int savingChunk(ImagenData img, FILE **fp, int dim, int offset);
int convolve2D(int* inbuf, int* outbuf, int sizeX, int sizeY, float* kernel, int ksizeX, int ksizeY);
void freeImagestructure(ImagenData *src);

// =========================================================================
// Funciones Originales (Sin Modificar para asegurar compatibilidad)
// =========================================================================

ImagenData initimage(char* nombre, FILE **fp,int partitions, int halo){
    char c; char comentario[300]; int i=0,chunk=0;
    ImagenData img=NULL;
    if ((*fp=fopen(nombre,"r"))==NULL){ perror("Error: "); }
    else{
        img=(ImagenData) malloc(sizeof(struct imagenppm));
        fscanf(*fp,"%c%d ",&c,&(img->P));
        while((c=fgetc(*fp))!= '\n'){comentario[i]=c;i++;}
        comentario[i]='\0';
        img->comentario = calloc(strlen(comentario),sizeof(char));
        strcpy(img->comentario,comentario);
        fscanf(*fp,"%d %d %d",&img->ancho,&img->altura,&img->maxcolor);
        chunk = img->ancho*img->altura / partitions;
        chunk = chunk + img->ancho * halo;
        if ((img->R=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
        if ((img->G=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
        if ((img->B=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    }
    return img;
}

ImagenData duplicateImageData(ImagenData src, int partitions, int halo){
    int chunk=0;
    ImagenData dst=(ImagenData) malloc(sizeof(struct imagenppm));
    dst->P=src->P;
    dst->comentario = calloc(strlen(src->comentario),sizeof(char));
    strcpy(dst->comentario,src->comentario);
    dst->ancho=src->ancho; dst->altura=src->altura; dst->maxcolor=src->maxcolor;
    chunk = dst->ancho*dst->altura / partitions;
    chunk = chunk + src->ancho * halo;
    if ((dst->R=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    if ((dst->G=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    if ((dst->B=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    return dst;
}

int readImage(ImagenData img, FILE **fp, int dim, int halosize, long *position){
    int i=0, k=0,haloposition=0;
    if (fseek(*fp,*position,SEEK_SET)) perror("Error: ");
    haloposition = dim-(img->ancho*halosize*2);
    for(i=0;i<dim;i++) {
        if (halosize != 0 && i == haloposition) *position=ftell(*fp);
        fscanf(*fp,"%d %d %d ",&img->R[i],&img->G[i],&img->B[i]);
        k++;
    }
    return 0;
}

kernelData leerKernel(char* nombre){
    FILE *fp; int i=0; kernelData kern=NULL;
    fp=fopen(nombre,"r");
    if(!fp){ perror("Error: "); }
    else{
        kern=(kernelData) malloc(sizeof(struct structkernel));
        fscanf(fp,"%d,%d,", &kern->kernelX, &kern->kernelY);
        kern->vkern = (float *)malloc(kern->kernelX*kern->kernelY*sizeof(float));
        for (i=0;i<(kern->kernelX*kern->kernelY)-1;i++){ fscanf(fp,"%f,",&kern->vkern[i]); }
        fscanf(fp,"%f",&kern->vkern[i]);
        fclose(fp);
    }
    return kern;
}

int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position){
    if ( (*fp=fopen(nombre,"w")) == NULL ){ perror("Error: "); return -1; }
    fprintf(*fp,"P%d\n%s\n%d %d\n%d\n",img->P,img->comentario,img->ancho,img->altura,img->maxcolor);
    *position = ftell(*fp);
    return 0;
}

int savingChunk(ImagenData img, FILE **fp, int dim, int offset){
    int i,k=0;
    for(i=offset;i<dim+offset;i++){
        fprintf(*fp,"%d %d %d ",img->R[i],img->G[i],img->B[i]);
        k++;
    }
    return 0;
}

void freeImagestructure(ImagenData *src){
    free((*src)->comentario); free((*src)->R); free((*src)->G); free((*src)->B); free(*src);
}

int convolve2D(int* in, int* out, int dataSizeX, int dataSizeY, float* kernel, int kernelSizeX, int kernelSizeY) {
    int i, j, m, n;
    int *inPtr, *inPtr2, *outPtr;
    float *kPtr;
    int kCenterX, kCenterY;
    int rowMin, rowMax, colMin, colMax;
    float sum;
    
    if(!in || !out || !kernel) return -1;
    if(dataSizeX <= 0 || kernelSizeX <= 0) return -1;
    
    kCenterX = (int)kernelSizeX / 2;
    kCenterY = (int)kernelSizeY / 2;
    
    inPtr = inPtr2 = &in[dataSizeX * kCenterY + kCenterX];
    outPtr = out;
    kPtr = kernel;
    
    // Aquí puedes añadir tu #pragma omp parallel for si quieres explotar OpenMP
    for(i= 0; i < dataSizeY; ++i) {
        rowMax = i + kCenterY;
        rowMin = i - dataSizeY + kCenterY;
        for(j = 0; j < dataSizeX; ++j) {
            colMax = j + kCenterX;
            colMin = j - dataSizeX + kCenterX;
            sum = 0;
            for(m = 0; m < kernelSizeY; ++m) {
                if(m <= rowMax && m > rowMin) {
                    for(n = 0; n < kernelSizeX; ++n) {
                        if(n <= colMax && n > colMin)
                            sum += *(inPtr - n) * *kPtr;
                        ++kPtr;
                    }
                } else kPtr += kernelSizeX;
                inPtr -= dataSizeX;
            }
            if(sum >= 0) *outPtr = (int)(sum + 0.5f);
            else *outPtr = (int)(sum - 0.5f);
            kPtr = kernel;
            inPtr = ++inPtr2;
            ++outPtr;
        }
    }
    return 0;
}


// =========================================================================
// MAIN FUNCION CON MPI ESTATICO
// =========================================================================
int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(argc != 5) {
        if(rank == 0) {
            printf("Usage: %s <image-file> <kernel-file> <result-file> <partitions>\n", argv[0]);
        }
        MPI_Finalize();
        return -1;
    }

    double tstart = 0, tend = 0;
    if(rank == 0) tstart = MPI_Wtime();

    // 1. GESTIÓN DEL KERNEL (Rank 0 lee, y comparte a los demás)
    kernelData kern = NULL;
    int kParams[2];
    
    if (rank == 0) {
        kern = leerKernel(argv[2]);
        kParams[0] = kern->kernelX;
        kParams[1] = kern->kernelY;
    } else {
        kern = (kernelData) malloc(sizeof(struct structkernel));
    }
    
    // Broadcast de las dimensiones del kernel
    MPI_Bcast(kParams, 2, MPI_INT, 0, MPI_COMM_WORLD);
    
    if (rank != 0) {
        kern->kernelX = kParams[0];
        kern->kernelY = kParams[1];
        kern->vkern = (float *)malloc(kern->kernelX * kern->kernelY * sizeof(float));
    }
    // Broadcast de la matriz de valores del kernel
    MPI_Bcast(kern->vkern, kern->kernelX * kern->kernelY, MPI_FLOAT, 0, MPI_COMM_WORLD);

    int halo = (size == 1) ? 0 : (kern->kernelY / 2) * 2;

    // 2. GESTIÓN DE LA IMAGEN CENTRAL (Solo Rank 0 lee la imagen entera)
    ImagenData source = NULL, output = NULL;
    FILE *fpsrc=NULL, *fpdst=NULL;
    long position = 0;
    int imgParams[2]; // [ancho, altura]

    if (rank == 0) {
        // Cargamos toda la imagen en el rank 0 (partitions = 1)
        source = initimage(argv[1], &fpsrc, 1, 0); 
        readImage(source, &fpsrc, source->ancho * source->altura, 0, &position);
        fclose(fpsrc);
        
        output = duplicateImageData(source, 1, 0);
        
        imgParams[0] = source->ancho;
        imgParams[1] = source->altura;
    }

    // Compartimos ancho y alto con todos los trabajadores
    MPI_Bcast(imgParams, 2, MPI_INT, 0, MPI_COMM_WORLD);
    int ancho = imgParams[0];
    int altura = imgParams[1];

    // 3. CÁLCULO DE BLOQUES (Distribución Estática por filas)
    int base_rows = altura / size;
    int start_row = rank * base_rows;
    // El último nodo se lleva el resto de filas si la división no es exacta
    int end_row = (rank == size - 1) ? altura : (rank + 1) * base_rows;
    
    int rows_to_compute = end_row - start_row;
    
    // Calcular tamaño de los Halos locales (Bordes superpuestos)
    int halo_top = (rank == 0) ? 0 : halo / 2;
    int halo_bot = (rank == size - 1) ? 0 : halo / 2;
    
    int total_rows = rows_to_compute + halo_top + halo_bot;
    int chunksize = total_rows * ancho;

    // Reservar memoria local para cada procesador
    int *local_R = malloc(chunksize * sizeof(int));
    int *local_G = malloc(chunksize * sizeof(int));
    int *local_B = malloc(chunksize * sizeof(int));
    int *local_out_R = malloc(chunksize * sizeof(int));
    int *local_out_G = malloc(chunksize * sizeof(int));
    int *local_out_B = malloc(chunksize * sizeof(int));

    // 4. REPARTO DE DATOS DESDE EL RANK 0 (Scatter manual con Halos)
    if (rank == 0) {
        // Copiar los datos propios del Rank 0
        int self_offset = (start_row - halo_top) * ancho; 
        memcpy(local_R, &source->R[self_offset], chunksize * sizeof(int));
        memcpy(local_G, &source->G[self_offset], chunksize * sizeof(int));
        memcpy(local_B, &source->B[self_offset], chunksize * sizeof(int));

        // Enviar datos al resto de nodos
        for (int p = 1; p < size; p++) {
            int p_start = p * base_rows;
            int p_end = (p == size - 1) ? altura : (p + 1) * base_rows;
            int p_top = (p == 0) ? 0 : halo / 2;
            int p_bot = (p == size - 1) ? 0 : halo / 2;
            int p_total = (p_end - p_start) + p_top + p_bot;
            int p_offset = (p_start - p_top) * ancho;
            int p_count = p_total * ancho;

            MPI_Send(&source->R[p_offset], p_count, MPI_INT, p, 0, MPI_COMM_WORLD);
            MPI_Send(&source->G[p_offset], p_count, MPI_INT, p, 1, MPI_COMM_WORLD);
            MPI_Send(&source->B[p_offset], p_count, MPI_INT, p, 2, MPI_COMM_WORLD);
        }
    } else {
        // Trabajadores reciben su pedazo con halos
        MPI_Recv(local_R, chunksize, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(local_G, chunksize, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(local_B, chunksize, MPI_INT, 0, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // 5. CÁLCULO DE LA CONVOLUCIÓN PARALELA
    // Todos los procesos hacen la convolución de su chunk local.
    convolve2D(local_R, local_out_R, ancho, total_rows, kern->vkern, kern->kernelX, kern->kernelY);
    convolve2D(local_G, local_out_G, ancho, total_rows, kern->vkern, kern->kernelX, kern->kernelY);
    convolve2D(local_B, local_out_B, ancho, total_rows, kern->vkern, kern->kernelX, kern->kernelY);

    // 6. RECOPILACIÓN DE LOS DATOS (Gathering)
    int compute_count = rows_to_compute * ancho; // Tamaño exacto sin contar los halos
    int out_offset = halo_top * ancho;           // Para saltarnos el cálculo inútil del halo superior

    if (rank == 0) {
        // Copiar los resultados propios del Rank 0 en la imagen final
        memcpy(&output->R[start_row * ancho], &local_out_R[out_offset], compute_count * sizeof(int));
        memcpy(&output->G[start_row * ancho], &local_out_G[out_offset], compute_count * sizeof(int));
        memcpy(&output->B[start_row * ancho], &local_out_B[out_offset], compute_count * sizeof(int));

        // Recibir los resultados limpios del resto de trabajadores
        for (int p = 1; p < size; p++) {
            int p_start = p * base_rows;
            int p_end = (p == size - 1) ? altura : (p + 1) * base_rows;
            int p_compute_count = (p_end - p_start) * ancho;
            int p_dest_offset = p_start * ancho;

            MPI_Recv(&output->R[p_dest_offset], p_compute_count, MPI_INT, p, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&output->G[p_dest_offset], p_compute_count, MPI_INT, p, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&output->B[p_dest_offset], p_compute_count, MPI_INT, p, 5, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    } else {
        // Los trabajadores envían sus cálculos al Rank 0
        MPI_Send(&local_out_R[out_offset], compute_count, MPI_INT, 0, 3, MPI_COMM_WORLD);
        MPI_Send(&local_out_G[out_offset], compute_count, MPI_INT, 0, 4, MPI_COMM_WORLD);
        MPI_Send(&local_out_B[out_offset], compute_count, MPI_INT, 0, 5, MPI_COMM_WORLD);
    }

    // 7. ESCRITURA Y FIN
    if (rank == 0) {
        initfilestore(output, &fpdst, argv[3], &position);
        savingChunk(output, &fpdst, ancho * altura, 0);
        fclose(fpdst);

        tend = MPI_Wtime();
        printf("Imatge: %s\n", argv[1]);
        printf("ISizeX : %d\n", source->ancho);
        printf("ISizeY : %d\n", source->altura);
        printf("Cores MPI : %d\n", size);
        printf("==============================\n");
        printf("Tiempo total paralelo transcurrido: %.6lf segundos\n", tend - tstart);
        
        freeImagestructure(&source);
        freeImagestructure(&output);
    }

    free(kern->vkern);
    free(kern);
    free(local_R); free(local_G); free(local_B);
    free(local_out_R); free(local_out_G); free(local_out_B);

    MPI_Finalize();
    return 0;
}